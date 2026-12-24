#ifndef SUPERDROPLET_PHASE_EXCHANGE_H_
#define SUPERDROPLET_PHASE_EXCHANGE_H_

#include <cmath>
#include <limits>
#include <AMReX_GpuPrint.H>
#include <AMReX_Math.H>
#include "AtmSim_NumConst.H"
#include "AtmSim_MicrophysicsConstants.H"


namespace LiquidVaporTransfer
{
    template <typename RT   >
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT ventCorrection ( const RT a_R,
                           const RT a_vent_coef1,
                           const RT a_vent_exp1,
                           const RT a_vent_coef2,
                           const RT a_vent_exp2,
                           const RT a_vent_cap       ) noexcept
    {
        RT x1 = a_vent_coef1 * std::pow(a_R, a_vent_exp1);
        RT x2 = a_vent_coef2 * std::pow(a_R, a_vent_exp2);
        RT fv = RT(1.0) + (x1*x2) / (x1 + x2);
        return std::min(fv, a_vent_cap);
    }


    template <typename RT   >
    struct radiusSqRate
    {
        RT L;
        RT K;
        RT Rv;
        RT rho_l;

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT rate_value ( const RT a_radius_sq,
                      const RT a_S,
                      const RT a_T,
                      const RT a_sat_press,
                      const RT a_D,
                      const RT a_a,
                      const RT a_b,
                      const RT a_solute_num,
                      const RT a_vent_mult     ) const noexcept
        {
            RT mean_free_path = 2*a_D/std::sqrt(8*a_T*Rv/PI);
            RT Kn = mean_free_path/std::sqrt(a_radius_sq);
            RT dcf = (1+Kn) / (1+2*Kn*(1+Kn));

            RT F_k = ( L/(Rv*a_T) - RT(1.0)) * ((L*rho_l) / (K*a_T));
            RT F_d = (rho_l*Rv*a_T) / (dcf*a_D*a_sat_press);

            RT inv_radius = RT(1.0)/std::sqrt(a_radius_sq);
            RT inv_radius_cubed = inv_radius*inv_radius*inv_radius;

            RT alpha = RT(2.0) * (a_S-RT(1.0)) / (F_k + F_d);
            RT retval = alpha;

            RT beta = -RT(2.0) * (a_a/a_T) / (F_k + F_d);
            retval += beta*inv_radius;

            RT gamma = RT(2.0) * a_b * a_solute_num / (F_k + F_d);
            retval += gamma*inv_radius_cubed;

            return a_vent_mult * retval;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT rate_slope ( const RT a_radius_sq,
                     const RT a_T,
                     const RT a_sat_press,
                     const RT a_D,
                     const RT a_a,
                     const RT a_b,
                     const RT a_solute_num,
                     const RT a_vent_mult     ) const noexcept
        {
            RT mean_free_path = 2*a_D/std::sqrt(8*a_T*Rv/PI);
            RT Kn = mean_free_path/std::sqrt(a_radius_sq);
            RT dcf = (1+Kn) / (1+2*Kn*(1+Kn));

            RT F_k = ( L/(Rv*a_T) - RT(1.0)) * ((L*rho_l) / (K*a_T));
            RT F_d = (rho_l*Rv*a_T) / (dcf*a_D*a_sat_press);

            RT inv_radius = RT(1.0)/std::sqrt(a_radius_sq);
            RT inv_radius_3 = inv_radius*inv_radius*inv_radius;
            RT inv_radius_5 = inv_radius_3*inv_radius*inv_radius;

            RT retval = RT(0.0);

            RT beta = -RT(2.0) * (a_a/a_T) / (F_k + F_d);
            retval -= half_value * beta*inv_radius_3;

            RT gamma = RT(2.0) * a_b * a_solute_num / (F_k + F_d);
            retval -= half_value * three*gamma*inv_radius_5;

            return a_vent_mult * retval;
        }

    };

    template<typename NE  , typename RT  >
    struct IterativeRootSolver
    {
        const NE  m_eq_model;

        RT  m_rtol;
        RT  m_atol;
        RT  m_step_floor;
        int m_max_iters;

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void operator()  (  RT&             a_u,
                            RT&             a_r,
                            const RT&       a_lin_coef,
                            const RT&       a_S,
                            const RT&       a_T,
                            const RT&       a_sat_press,
                            const RT&       a_D,
                            const RT&       a_a,
                            const RT&       a_b,
                            const RT&       a_solute_num,
                            const RT&       a_vent_mult,
                            RT&             a_abs_residual,
                            RT&             a_rel_residual     ,
                            bool&           a_root_found
                          ) const
        {
            a_root_found = false;
            RT initial_residual = RT(0.0);

            for (int k = 0; k < m_max_iters; k++) {
                RT residual = a_lin_coef * a_u
                              - (   a_r
                                  + m_eq_model.rate_value( a_u, a_S, a_T, a_sat_press, a_D, a_a, a_b, a_solute_num, a_vent_mult ) );
                a_abs_residual = std::abs(residual);

                if (k == 0) {
                    if (a_abs_residual > 0) {
                        initial_residual = a_abs_residual;
                    } else {
                        initial_residual = RT(1.0);
                    }
                }
                a_rel_residual = a_abs_residual / initial_residual;

                if (a_abs_residual <= m_atol) {
                    a_root_found = true;
                    break;
                }
                if (a_rel_residual <= m_rtol) {
                    a_root_found = true;
                    break;
                }
                if (!amrex::Math::isfinite(a_abs_residual)) {
                    a_root_found = false;
                    break;
                }

                RT slope = a_lin_coef - m_eq_model.rate_slope( a_u, a_T, a_sat_press, a_D, a_a, a_b, a_solute_num, a_vent_mult );
                RT du = RT(0.0);
                du = - residual / slope;

                RT update_mag = std::abs(du);
                RT state_mag = std::abs(a_u);
                const RT step_floor = std::max(m_step_floor, std::numeric_limits<RT>::epsilon());
                if (state_mag > RT(0.0) && update_mag/state_mag <= step_floor) {
                    a_root_found = true;
                    break;
                }

                a_u += du;
                if (a_u <= RT(0.0)) {
                    a_root_found = false;
                    break;
                }
            }
        }
    };

    template<   typename ODE  ,
                typename IterativeRootSolver  ,
                typename RT   >
    struct TI
    {
        const ODE m_rate_model;
        const IterativeRootSolver m_root_solver;

        RT m_end_time;
        RT m_ray_step_limit;
        RT m_S;
        RT m_T;
        RT m_sat_press;
        RT m_D;
        RT m_a;
        RT m_b;
        RT m_solute_num;

        RT m_courant;
        RT m_atol;
        RT m_rtol;
        RT m_step_floor;

        bool m_adaptive_step;
        bool m_verbose;

        bool m_vent_enabled;
        RT m_ventilation_alpha1;
        RT m_ventilation_beta1;
        RT m_ventilation_alpha2;
        RT m_ventilation_beta2;
        RT m_ventilation_cap;

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT ventMultiplier (const RT& a_u) const
        {
            if (!m_vent_enabled) { return RT(1.0); }
            return ventCorrection( std::sqrt(a_u),
                                      m_ventilation_alpha1, m_ventilation_beta1,
                                      m_ventilation_alpha2, m_ventilation_beta2,
                                      m_ventilation_cap );
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT courantStepSize (const RT& a_u) const
        {
            RT tau = m_rate_model.rate_slope(a_u, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));
            return m_courant / std::sqrt(tau*tau);
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT estimateTimeScale (const RT& a_u) const
        {
            return m_rate_model.rate_slope(a_u, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT clampStepToEnd (RT dt, RT cur_time) const
        {
            if ((cur_time + dt) > m_end_time) {
                dt = m_end_time - cur_time;
            }
            return dt;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        bool isStepBelowFloor (RT dt, RT tau) const
        {
            return (dt < (RT(1.0e-12) * m_courant / std::sqrt(tau*tau)))
                && (dt < (RT(1.0e-12) * m_end_time));
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT evalDerivative (const RT& a_u) const
        {
            return m_rate_model.rate_value(a_u, m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void logStepSummary (RT cur_time, RT dt, RT tau, RT radius, RT rel_step) const
        {
            if (m_verbose) {
                AMREX_DEVICE_PRINTF("Time %1.2e, dt = %1.2e, cfl = %1.1e, radius = %1.4e, rel_step = %1.1e\n",
                                    cur_time, dt, dt * std::sqrt(tau*tau), radius, rel_step);
            }
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void logNewtonSummary (RT cur_time, RT dt, RT tau, RT radius, RT rel_step,
                                  RT abs_residual, RT rel_residual, bool converged) const
        {
            if (m_verbose) {
                AMREX_DEVICE_PRINTF("Time %1.2e, dt = %1.2e, cfl = %1.1e, radius = %1.4e, rel_step = %1.1e\n",
                                    cur_time, dt, dt * std::sqrt(tau*tau), radius, rel_step);
                AMREX_DEVICE_PRINTF("    norms = %1.3e (abs), %1.3e (rel), converged = %s\n",
                                    abs_residual, rel_residual, (converged ? "yes" : "no"));
            }
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void embeddedRk3 ( RT& a_u,
                     bool& a_integration_ok    ) const
        {
            RT cur_time = RT(0.0);
            a_integration_ok = true;

            RT tau = m_rate_model.rate_slope(a_u, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));
            RT dt = m_courant / std::sqrt(tau*tau);

            RT dt_new = dt;
            RT a_u_last_old = a_u;

            int step_count = 0;
            while ((cur_time < m_end_time) && (step_count < m_ray_step_limit)) {

                if (!m_adaptive_step) {
                    tau = m_rate_model.rate_slope(a_u, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));
                    dt = m_courant / std::sqrt(tau*tau);
                } else {
                    dt = dt_new;
                }

                if ((cur_time + dt) > m_end_time) {
                    dt = m_end_time - cur_time;
                }
                if (!amrex::Math::isfinite(dt)) {
                    a_integration_ok = false;
                    break;
                }

                RT velocity_iterate = RT(0.0);
                bool step_passed = false;
                while (!step_passed) {

                    if (    (dt < (RT(1.0e-12)*m_courant/std::sqrt(tau*tau)))
                         && (dt < (RT(1.0e-12)*m_end_time)) ) {
                        break;
                    }

                    RT u1 = a_u;
                    if (u1 <= 0) {
                        dt *= half_value;
                        continue;
                    }
                    RT f1 = m_rate_model.rate_value(u1, m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));

                    RT u2 = a_u + half_value*dt*f1;
                    if (u2 <= 0) {
                        dt *= half_value;
                        continue;
                    }
                    RT f2 = m_rate_model.rate_value(u2, m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));

                    RT u3 = a_u + RT(0.75)*dt*f2;
                    if (u3 <= 0) {
                        dt *= half_value;
                        continue;
                    }
                    RT f3 = m_rate_model.rate_value(u3, m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));

                    RT u4 = a_u + (RT(1.0)/RT(9.0))*dt * (RT(2.0)*f1 + three*f2 + RT(4.0)*f3);
                    if (u4 <= 0) {
                        dt *= half_value;
                        continue;
                    }
                    RT f4 = m_rate_model.rate_value(u4, m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u));

                    velocity_iterate = u4;

                    if (m_adaptive_step) {
                        RT embed_estimate = a_u + (RT(1.0)/RT(24.0))*dt * (RT(7.0)*f1 + RT(6.0)*f2 + RT(8.0)*f3 + three*f4);
                        RT err = std::sqrt((velocity_iterate-embed_estimate)*(velocity_iterate-embed_estimate));
                        RT tol = m_atol + m_rtol * std::max(a_u, a_u_last_old);
                        RT E = err / tol;
                        dt_new = dt / std::cbrt(E);
                    }

                    if (amrex::Math::isfinite(velocity_iterate)) {
                        if (velocity_iterate > 0) {
                            step_passed = true;
                            break;
                        }
                    }
                    dt *= half_value;
                }

                if (step_passed) {

                    RT rel_step = std::sqrt((a_u-velocity_iterate)*(a_u-velocity_iterate)/(a_u*a_u));
                    a_u_last_old = a_u;
                    a_u = velocity_iterate;
                    cur_time += dt;

                    if (m_verbose) {
                        AMREX_DEVICE_PRINTF( "Time %1.2e, dt = %1.2e, cfl = %1.1e, radius = %1.4e, rel_step = %1.1e\n",
                                cur_time, dt, dt * std::sqrt(tau*tau), std::sqrt(a_u), rel_step);
                    }
                    if (rel_step < m_step_floor) {
                        break;
                    }

                } else {

                    a_integration_ok = false;
                    break;

                }

                step_count++;
            }

            return;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void rk4 ( RT& a_u,
                   bool& a_integration_ok    ) const
        {
            RT cur_time = RT(0.0);
            a_integration_ok = true;

            int step_count = 0;
            while ((cur_time < m_end_time) && (step_count < m_ray_step_limit)) {

                RT tau = estimateTimeScale(a_u);
                RT dt = m_courant / std::sqrt(tau*tau);
                dt = clampStepToEnd(dt, cur_time);
                if (!amrex::Math::isfinite(dt)) {
                    a_integration_ok = false;
                    break;
                }

                RT velocity_iterate = RT(0.0);
                bool step_passed = false;
                while (!step_passed) {

                    if (isStepBelowFloor(dt, tau)) { break; }

                    RT u1 = a_u;
                    if (u1 <= 0) { dt *= half_value; continue; }
                    RT f1 = evalDerivative(u1);

                    RT u2 = a_u + half_value*dt*f1;
                    if (u2 <= 0) { dt *= half_value; continue; }
                    RT f2 = evalDerivative(u2);

                    RT u3 = a_u + half_value*dt*f2;
                    if (u3 <= 0) { dt *= half_value; continue; }
                    RT f3 = evalDerivative(u3);

                    RT u4 = a_u + dt*f3;
                    if (u4 <= 0) { dt *= half_value; continue; }
                    RT f4 = evalDerivative(u4);

                    velocity_iterate = a_u + dt*(f1 + RT(2.0)*f2 + RT(2.0)*f3 + f4)/RT(6.0);

                    if (amrex::Math::isfinite(velocity_iterate) && (velocity_iterate > 0)) {
                        step_passed = true;
                        break;
                    }
                    dt *= half_value;
                }

                if (step_passed) {
                    RT rel_step = std::sqrt((a_u-velocity_iterate)*(a_u-velocity_iterate)/(a_u*a_u));
                    a_u = velocity_iterate;
                    cur_time += dt;
                    logStepSummary(cur_time, dt, tau, std::sqrt(a_u), rel_step);
                    if (rel_step < m_step_floor) { break; }
                } else {
                    a_integration_ok = false;
                    break;
                }

                step_count++;
            }

            return;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void be ( RT& a_u,
                  bool& a_integration_ok    ) const
        {
            RT cur_time = RT(0.0);
            a_integration_ok = true;

            int step_count = 0;
            while ((cur_time < m_end_time) && (step_count < m_ray_step_limit)) {

                RT tau = estimateTimeScale(a_u);
                RT dt = m_courant / std::sqrt(tau*tau);
                dt = clampStepToEnd(dt, cur_time);
                if (!amrex::Math::isfinite(dt)) {
                    a_integration_ok = false;
                    break;
                }

#ifdef AMREX_USE_FLOAT
                RT abs_residual = std::numeric_limits<float>::max();
                RT rel_residual = std::numeric_limits<float>::max();
#else
                RT abs_residual = std::numeric_limits<double>::max();
                RT rel_residual = std::numeric_limits<double>::max();
#endif
                bool converged = false;

                RT velocity_iterate = RT(0.0);
                bool step_passed = false;
                while (!step_passed) {

                    if (isStepBelowFloor(dt, tau)) { break; }

                    RT mu = RT(1.0) / dt;
                    RT rhs = mu * a_u;
                    velocity_iterate = a_u;
                    m_root_solver(velocity_iterate, rhs, mu,
                             m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u),
                             abs_residual, rel_residual, converged);

                    if (converged && amrex::Math::isfinite(velocity_iterate) && (velocity_iterate > 0)) {
                        step_passed = true;
                        break;
                    }
                    dt *= half_value;
                }

                if (step_passed) {
                    RT rel_step = std::sqrt((a_u-velocity_iterate)*(a_u-velocity_iterate)/(a_u*a_u));
                    a_u = velocity_iterate;
                    cur_time += dt;
                    logNewtonSummary(cur_time, dt, tau, std::sqrt(a_u), rel_step,
                                        abs_residual, rel_residual, converged);
                    if (rel_step < m_step_floor) { break; }
                } else {
                    a_integration_ok = false;
                    break;
                }

                step_count++;
            }

            return;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void cn ( RT& a_u,
                  bool& a_integration_ok    ) const
        {
            RT cur_time = RT(0.0);
            a_integration_ok = true;

            int step_count = 0;
            while ((cur_time < m_end_time) && (step_count < m_ray_step_limit)) {

                RT tau = estimateTimeScale(a_u);
                RT dt = m_courant / std::sqrt(tau*tau);
                dt = clampStepToEnd(dt, cur_time);
                if (!amrex::Math::isfinite(dt)) {
                    a_integration_ok = false;
                    break;
                }

                RT abs_residual = std::numeric_limits<RT>::max();
                RT rel_residual = std::numeric_limits<RT>::max();
                bool converged = false;

                RT velocity_iterate = RT(0.0);
                bool step_passed = false;
                while (!step_passed) {

                    if (isStepBelowFloor(dt, tau)) { break; }

                    RT mu = RT(1.0) / (half_value*dt);
                    RT u1 = a_u;
                    RT f1 = evalDerivative(u1);

                    RT u2 = u1;
                    RT rhs = mu * (a_u + half_value*dt*f1);
                    m_root_solver(u2, rhs, mu,
                             m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u),
                             abs_residual, rel_residual, converged);
                    if (u2 <= 0) { dt *= half_value; continue; }
                    RT f2 = evalDerivative(u2);

                    velocity_iterate = a_u + half_value * dt * (f1 + f2);

                    if (converged && amrex::Math::isfinite(velocity_iterate) && (velocity_iterate > 0)) {
                        step_passed = true;
                        break;
                    }
                    dt *= half_value;
                }

                if (step_passed) {
                    RT rel_step = std::sqrt((a_u-velocity_iterate)*(a_u-velocity_iterate)/(a_u*a_u));
                    a_u = velocity_iterate;
                    cur_time += dt;
                    logNewtonSummary(cur_time, dt, tau, std::sqrt(a_u), rel_step,
                                        abs_residual, rel_residual, converged);
                    if (rel_step < m_step_floor) { break; }
                } else {
                    a_integration_ok = false;
                    break;
                }

                step_count++;
            }

            return;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void implicitRk2 ( RT& a_u,
                       bool& a_integration_ok    ) const
        {
            RT cur_time = RT(0.0);
            a_integration_ok = true;

            int step_count = 0;
            while ((cur_time < m_end_time) && (step_count < m_ray_step_limit)) {

                RT tau = estimateTimeScale(a_u);
                RT dt = m_courant / std::sqrt(tau*tau);
                dt = clampStepToEnd(dt, cur_time);
                if (!amrex::Math::isfinite(dt)) {
                    a_integration_ok = false;
                    break;
                }

                bool converged = false;
                RT abs_residual = std::numeric_limits<RT>::max();
                RT rel_residual = std::numeric_limits<RT>::max();

                RT velocity_iterate = RT(0.0);
                bool step_passed = false;
                while (!step_passed) {

                    if (isStepBelowFloor(dt, tau)) {
                        break;
                    }
                    RT mu = RT(1.0) / dt;

                    converged = true;
                    abs_residual = RT(0.0);
                    rel_residual = RT(0.0);

                    RT u1 = a_u;
                    {
                        RT rhs = mu * a_u;
                        RT abs_residual_i = std::numeric_limits<RT>::max();
                        RT rel_residual_i = std::numeric_limits<RT>::max();
                        bool root_found_i = false;
                        m_root_solver( u1, rhs, mu,
                                  m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u),
                                  abs_residual_i, rel_residual_i, root_found_i );
                        converged = converged && root_found_i;
                        abs_residual = std::max(abs_residual, abs_residual_i);
                        rel_residual = std::max(rel_residual, rel_residual_i);
                    }
                    if (u1 <= 0) {
                        dt *= half_value;
                        continue;
                    }
                    RT f1 = evalDerivative(u1);

                    RT u2 = u1;
                    {
                        RT rhs = mu * (a_u - dt*f1);
                        RT abs_residual_i = std::numeric_limits<RT>::max();
                        RT rel_residual_i = std::numeric_limits<RT>::max();
                        bool root_found_i = false;
                        m_root_solver( u2, rhs, mu,
                                  m_S, m_T, m_sat_press, m_D, m_a, m_b, m_solute_num, ventMultiplier(a_u),
                                  abs_residual_i, rel_residual_i, root_found_i );
                        converged = converged && root_found_i;
                        abs_residual = std::max(abs_residual, abs_residual_i);
                        rel_residual = std::max(rel_residual, rel_residual_i);
                    }
                    if (u2 <= 0) {
                        dt *= half_value;
                        continue;
                    }
                    RT f2 = evalDerivative(u2);

                    velocity_iterate = a_u + half_value * dt * (f1 + f2);

                    if (converged) {
                        if (amrex::Math::isfinite(velocity_iterate)) {
                            if (velocity_iterate > 0) {
                                step_passed = true;
                                break;
                            }
                        }
                    }
                    dt *= half_value;
                }

                if (step_passed) {

                    RT rel_step = std::sqrt((a_u-velocity_iterate)*(a_u-velocity_iterate)/(a_u*a_u));
                    a_u = velocity_iterate;
                    cur_time += dt;

                    logNewtonSummary(cur_time, dt, tau, std::sqrt(a_u), rel_step,
                                        abs_residual, rel_residual, converged);
                    if (rel_step < m_step_floor) {
                        break;
                    }

                } else {

                    a_integration_ok = false;
                    break;

                }

                step_count++;
            }

            return;
        }

    };
}

namespace DropMassExchange_SV
{
    template <typename RT   >
    struct massRate
    {
        RT L;
        RT K;
        RT Rv;
        RT ice_sp_density;

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT habitGrowthRatio ( const RT a_T   ) const noexcept
        {
            static constexpr amrex::Real habit_table[121] = {
                amrex::Real(1.000000e+00), amrex::Real(9.799412e-01), amrex::Real(9.600636e-01), amrex::Real(9.399397e-01), amrex::Real(9.200258e-01),
                amrex::Real(9.001191e-01), amrex::Real(8.800351e-01), amrex::Real(8.570378e-01), amrex::Real(8.340652e-01), amrex::Real(8.109611e-01),
                amrex::Real(7.830689e-01), amrex::Real(7.550922e-01), amrex::Real(7.030723e-01), amrex::Real(5.370318e-01), amrex::Real(4.677351e-01),
                amrex::Real(5.248075e-01), amrex::Real(6.309573e-01), amrex::Real(8.128305e-01), amrex::Real(1.096478e+00), amrex::Real(1.479108e+00),
                amrex::Real(1.905461e+00), amrex::Real(2.089296e+00), amrex::Real(2.290868e+00), amrex::Real(2.398833e+00), amrex::Real(2.454709e+00),
                amrex::Real(2.426610e+00), amrex::Real(2.371374e+00), amrex::Real(2.290868e+00), amrex::Real(2.137962e+00), amrex::Real(1.995262e+00),
                amrex::Real(1.862087e+00), amrex::Real(1.737801e+00), amrex::Real(1.621810e+00), amrex::Real(1.513561e+00), amrex::Real(1.396368e+00),
                amrex::Real(1.288250e+00), amrex::Real(1.188502e+00), amrex::Real(1.096478e+00), amrex::Real(1.000000e+00), amrex::Real(9.225714e-01),
                amrex::Real(8.511380e-01), amrex::Real(7.852356e-01), amrex::Real(7.244360e-01), amrex::Real(6.683439e-01), amrex::Real(6.165950e-01),
                amrex::Real(5.754399e-01), amrex::Real(5.370318e-01), amrex::Real(5.011872e-01), amrex::Real(4.677351e-01), amrex::Real(4.365158e-01),
                amrex::Real(4.073803e-01), amrex::Real(3.801894e-01), amrex::Real(3.548134e-01), amrex::Real(3.311311e-01), amrex::Real(3.162278e-01),
                amrex::Real(3.019952e-01), amrex::Real(2.917427e-01), amrex::Real(2.851018e-01), amrex::Real(2.818383e-01), amrex::Real(2.786121e-01),
                amrex::Real(2.754229e-01), amrex::Real(2.786121e-01), amrex::Real(2.818383e-01), amrex::Real(2.851018e-01), amrex::Real(2.917427e-01),
                amrex::Real(2.985383e-01), amrex::Real(3.090295e-01), amrex::Real(3.198895e-01), amrex::Real(3.311311e-01), amrex::Real(3.467369e-01),
                amrex::Real(3.672823e-01), amrex::Real(3.935501e-01), amrex::Real(4.265795e-01), amrex::Real(4.570882e-01), amrex::Real(4.897788e-01),
                amrex::Real(5.248075e-01), amrex::Real(5.623413e-01), amrex::Real(6.095369e-01), amrex::Real(6.606934e-01), amrex::Real(7.161434e-01),
                amrex::Real(7.852356e-01), amrex::Real(8.609938e-01), amrex::Real(9.549926e-01), amrex::Real(1.047129e+00), amrex::Real(1.148154e+00),
                amrex::Real(1.258925e+00), amrex::Real(1.380384e+00), amrex::Real(1.496236e+00), amrex::Real(1.603245e+00), amrex::Real(1.698244e+00),
                amrex::Real(1.778279e+00), amrex::Real(1.840772e+00), amrex::Real(1.883649e+00), amrex::Real(1.905461e+00), amrex::Real(1.905461e+00),
                amrex::Real(1.883649e+00), amrex::Real(1.862087e+00), amrex::Real(1.840772e+00), amrex::Real(1.798871e+00), amrex::Real(1.737801e+00),
                amrex::Real(1.698244e+00), amrex::Real(1.640590e+00), amrex::Real(1.584893e+00), amrex::Real(1.549173e+00), amrex::Real(1.513910e+00),
                amrex::Real(1.476046e+00), amrex::Real(1.452112e+00), amrex::Real(1.428894e+00), amrex::Real(1.412863e+00), amrex::Real(1.393157e+00),
                amrex::Real(1.376892e+00), amrex::Real(1.361131e+00), amrex::Real(1.348963e+00), amrex::Real(1.336903e+00), amrex::Real(1.327089e+00),
                amrex::Real(1.317953e+00), amrex::Real(1.308881e+00), amrex::Real(1.302867e+00), amrex::Real(1.293898e+00), amrex::Real(1.287953e+00),
                amrex::Real(1.279087e+00)
            };
            auto Temp_Celsius = a_T - RT(273.15);
            int n = std::min(std::max(static_cast<int>(std::round(RT(1.375)-RT(4.0)*Temp_Celsius)),1),121);
            return static_cast<RT>(habit_table[n-1]);

        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT kinetic_diffusive_sum ( const RT a_T,
                        const RT a_sat_press,
                        const RT a_D       ) const noexcept
        {
            auto F_k = (L/(Rv*a_T) - RT(1.0)) * (L / (K*a_T));
            auto F_d = (Rv*a_T) / (a_D*a_sat_press);
            return (F_k + F_d);
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT airViscosity ( const RT a_T   ) const noexcept
        {
            auto Temp_Celsius = a_T - RT(273.15);
            RT dyn_viscosity = RT(0.0);
            if( Temp_Celsius >= RT(0.0) ) {
                dyn_viscosity = ( RT(1.7180) + RT(4.9E-3)*Temp_Celsius ) * RT(1.E-5);
            } else {
                dyn_viscosity = ( RT(1.7180) + RT(4.9E-3)*Temp_Celsius -RT(1.2E-5)*Temp_Celsius*Temp_Celsius ) * RT(1.E-5);
            }
            return dyn_viscosity;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT dropCapacity ( const RT a_a,
                        const RT a_c    ) const noexcept
        {
            auto phi = a_c / a_a;
            const RT tiny = std::numeric_limits<RT>::min();
            auto prolate_eccentricity = std::sqrt(std::abs(RT(1.0) - RT(1.0)/(phi*phi)));
            auto oblate_eccentricity  = std::sqrt(amrex::min(std::abs(RT(1.0) - phi*phi), RT(1.0)));
            auto prolate_capacity = prolate_eccentricity*a_c / amrex::max(std::log((RT(1.0)+prolate_eccentricity)*phi), tiny);
            auto oblate_capacity  = oblate_eccentricity*a_a / amrex::max(std::asin(oblate_eccentricity), tiny);
            RT drop_capacity = RT(0.0);
            if(phi >= RT(1.001)) {
                drop_capacity = prolate_capacity;
            } else if (phi <= RT(0.999)) {
                drop_capacity = oblate_capacity;
            } else {
                drop_capacity = (RT(2.0)*a_a + a_c)/three;
            }
            return drop_capacity;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT ventIndex ( const RT a_a,
                   const RT a_c,
                   const RT a_fall_speed,
                   const RT a_T,
                   const RT a_medium_density,
                   const RT a_D       ) const noexcept
        {
            auto dyn_viscosity = airViscosity(a_T);
            auto max_extent = RT(2.0) * std::max(a_a, a_c);
            auto inertia_viscous_ratio = a_medium_density * max_extent * a_fall_speed / dyn_viscosity;
            auto schmidt = dyn_viscosity / (a_medium_density*a_D);
            auto vent_index = std::cbrt(schmidt) * std::sqrt(inertia_viscous_ratio);
            return vent_index;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT adjustedGrowthRatio ( const RT a_mass_delta,
                             const RT a_a,
                             const RT a_c,
                             const RT a_fall_speed,
                             const RT a_medium_density,
                             const RT a_T,
                             const RT a_D          ) const noexcept
        {
            auto drop_capacity = dropCapacity(a_a, a_c);
            auto vent_index = ventIndex(a_a, a_c, a_fall_speed, a_T, a_medium_density, a_D);
            RT shape_ratio = RT(0.0);
            if(vent_index <= RT(1.0)) {
               shape_ratio =    (RT(1.0) + RT(0.14)*vent_index*vent_index*std::sqrt(a_c/drop_capacity))
                         / (RT(1.0) + RT(0.14)*vent_index*vent_index*std::sqrt(a_a/drop_capacity));
            } else {
               shape_ratio =   (RT(0.86) + RT(0.28)*vent_index*std::sqrt(a_c/drop_capacity))
                        / (RT(0.86) + RT(0.28)*vent_index*std::sqrt(a_a/drop_capacity));
            }

            auto gr = habitGrowthRatio(a_T);
            if ((RT(2.0)*std::max(a_a,a_c) < RT(1.0e-5)) || (a_mass_delta <= RT(0.0))) { gr = RT(1.0); }
            auto adjusted_growth = gr * shape_ratio;
            if((a_mass_delta > RT(0.0)) && (a_c/a_a > RT(40.0))) { adjusted_growth = std::min(adjusted_growth,RT(1.0)); }

            return adjusted_growth;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT massToVolume ( const RT a_mass_delta,
                     const RT a_a,
                     const RT a_c,
                     const RT a_gas_density,
                     const RT a_S,
                     const RT a_T,
                     const RT a_sat_press,
                     const RT a_water_ice_sat_ratio,
                     const RT a_D               ) const noexcept
        {
            RT deposit_ice_dens = a_gas_density;
            auto gr = habitGrowthRatio(a_T);
            if (a_mass_delta > RT(0.0)) {
                if ((gr < RT(1.0)) && (a_a < RT(1.0e-4))) {
                    deposit_ice_dens = ice_sp_density;
                } else {
                    if (RT(2.0)*std::max(a_a,a_c) < RT(1.0e-5)) { gr = RT(1.0); }
                    auto excess_vapor_density = RT(1000.0) * (std::min(a_S,a_water_ice_sat_ratio) - RT(1.0)) / (kinetic_diffusive_sum(a_T,a_sat_press,a_D) * a_D);
                    deposit_ice_dens = ice_sp_density * std::exp(-three*std::max(excess_vapor_density-RT(0.05),RT(0.0))/gr);
                }
            }

            auto dvol = a_mass_delta / deposit_ice_dens;
            return dvol;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT logRadiusChange ( const RT a_adjusted_growth,
                        const RT a_log_vol_change    ) const noexcept
        {
            return a_log_vol_change / (a_adjusted_growth+RT(2.0));
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT rate_value ( const RT a_a,
                      const RT a_c,
                      const RT a_fall_speed,
                      const RT a_S,
                      const RT a_medium_density,
                      const RT a_T,
                      const RT a_sat_press,
                      const RT a_D       ) const noexcept
        {
            auto drop_capacity = dropCapacity(a_a, a_c);
            auto vent_index = ventIndex(a_a, a_c, a_fall_speed, a_T, a_medium_density, a_D);

            RT vent_multiplier = RT(0.0);
            if (vent_index <= RT(1.0)) { vent_multiplier = RT(1.0) + RT(0.14)*vent_index*vent_index; }
            else               { vent_multiplier = RT(0.86) + RT(0.28)*vent_index; }

            auto retval = RT(4.0)*PI * drop_capacity * (a_S-RT(1.0)) * vent_multiplier / kinetic_diffusive_sum(a_T, a_sat_press, a_D);
            return retval;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        RT meltingRate ( const RT a_a,
                      const RT a_c,
                      const RT a_fall_speed,
                      const RT a_T,
                      const RT a_env_press,
                      const RT a_sat_press_melt,
                      const RT a_medium_density,
                      const RT a_D,
                      const RT a_fusion_heat          ) const noexcept
        {
            auto drop_capacity = dropCapacity(a_a, a_c);
            auto vent_index = ventIndex(a_a, a_c, a_fall_speed, a_T, a_medium_density, a_D);

            RT vent_multiplier = RT(0.0);
            if (vent_index <= RT(1.0)) { vent_multiplier = RT(1.0) + RT(0.14)*vent_index*vent_index; }
            else               { vent_multiplier = RT(0.86) + RT(0.28)*vent_index; }

            RT T0 = RT(melt_temp);
            RT heat =   K * vent_multiplier * (a_T - T0)
                      + (L*a_D/Rv) * (a_env_press/a_T - a_sat_press_melt/T0) * vent_multiplier;
            return -(RT(4.0)*PI*drop_capacity/a_fusion_heat) * heat;
        }

    };

    template<   typename ODE  ,
                typename RT   >
    struct TI
    {
        const ODE m_rate_model;

        RT m_end_time;
        mutable RT m_time_step;
        RT m_ray_step_limit;

        RT m_a;
        RT m_c;
        RT m_term_vel;
        RT m_S;
        RT m_moist_dens;
        RT m_T;
        RT m_sat_press;
        RT m_D;

        bool m_verbose;

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        void fe ( RT& a_u,
                  bool& a_integration_ok    ) const
        {
            RT cur_time = RT(0.0);
            a_integration_ok = true;

            int step_count = 0;
            while ((cur_time < m_end_time) && (step_count < m_ray_step_limit)) {

                if ((cur_time + m_time_step) > m_end_time) {
                    m_time_step = m_end_time - cur_time;
                }

                RT rhs = m_rate_model.rate_value(m_a, m_c, m_term_vel, m_S, m_moist_dens, m_T, m_sat_press, m_D);
                RT velocity_iterate = a_u + m_time_step*rhs;
                if (!amrex::Math::isfinite(velocity_iterate)) {
                    a_integration_ok = false;
                    break;
                }

                RT rel_step = std::sqrt((a_u-velocity_iterate)*(a_u-velocity_iterate)/(a_u*a_u));
                a_u = velocity_iterate;
                cur_time += m_time_step;

                if (m_verbose) {
                    AMREX_DEVICE_PRINTF( "Time %1.2e, m_time_step = %1.2e, mass = %1.4e, rel_step = %1.1e\n",
                                         cur_time, m_time_step, a_u, rel_step);
                }

                step_count++;
            }

            return;
        }

    };
}

#endif
