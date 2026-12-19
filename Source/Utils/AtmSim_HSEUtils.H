#ifndef ATMSIM_HYDROSTATIC_H_
#define ATMSIM_HYDROSTATIC_H_

#include <AMReX_Math.H>

#include <limits>

#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"


namespace HydrostaticUtils
{
    using namespace amrex;

    constexpr int  solve_max_iter = 20;
    constexpr Real newton_pressure_floor = Real(1.e-10);

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    Real
    newton_pressure_tolerance (const Real P)
    {
        const Real abs_tol = newton_pressure_floor;
        return amrex::max(abs_tol, Real(4) * std::numeric_limits<Real>::epsilon() * std::abs(P));
    }

#ifdef AMREX_USE_FLOAT
    const amrex::Real TOL = Real(1.e-4);
#else
    const amrex::Real TOL = Real(1.e-8);
#endif

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    void
    Hydrostatic_layer_solve (const Real& dry_r_over_spheat,
                        const Real& dz,
                        const Real& g,
                        const Real& C,
                        const Real& Th,
                        const Real& T,
                        const Real& qt,
                        const Real& qv,
                        Real& P,
                        Real& rd,
                        Real& F,
                        const bool& preserve_theta)
    {
        if (!(P > amrex::Real(0)) || !(rd > amrex::Real(0)) || !amrex::Math::isfinite(F)) {
            AMREX_DEVICE_PRINTF("ERROR: HSE Newton started from an invalid state: P = %e, rd = %e, F = %e\n",
                                double(P), double(rd), double(F));
            AMREX_DEVICE_PRINTF("       Check the surface pressure/temperature used to seed the integration%s\n", "");
        }
        AMREX_ALWAYS_ASSERT(P > amrex::Real(0) && rd > amrex::Real(0) && amrex::Math::isfinite(F));

        int iter=0;
        bool converged = false;
        while (iter < solve_max_iter) {
            const bool is_final_iter = converged;
            converged = (std::abs(F) <= newton_pressure_tolerance(P));
            if (is_final_iter || (converged && F == Real(0))) { break; }

            Real drho_dp = (preserve_theta) ? inv_gamma * rd / P : rd / P;
            Real dres_dp = one + half_value*(one + qt)*drho_dp*g*dz;
            P -= F/dres_dp;
            if (P < Real(1.e3)) amrex::Warning("P < 1000 [Pa]; Domain height may be too large...");
            AMREX_ALWAYS_ASSERT(P > amrex::Real(0));

            rd = (preserve_theta) ? getRhoFromThetaPressure(Th, P, dry_r_over_spheat, qv) :
                                 getRhoFromTempPressure(T , P, qv);
            AMREX_ALWAYS_ASSERT(rd > amrex::Real(0));
            Real rho_total = rd * (one + qt);
            F = P + half_value*rho_total*g*dz + C;
            ++iter;
        }
        if (!converged) {
            AMREX_DEVICE_PRINTF("WARNING: HSE Newton iterations did not converge to tolerance!\n%s", "");
            AMREX_DEVICE_PRINTF("HSE Newton tol: %e %e\n",double(F),double(newton_pressure_tolerance(P)));
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    void
    init_isentropic_hse_uniform_dz (const amrex::Real& r_topsoil,
                                     const amrex::Real& pottemp,
                                     amrex::Real* r,
                                     amrex::Real* p,
                                     const amrex::Real& dz,
                                     const amrex::Real& z_domain_bottom,
                                     const int klo, const int khi,
                                     const amrex::Real gravitational_accel)
    {
      int hse_first_k;


      const Real hz = z_domain_bottom + half_value*dz;

      r[klo] = r_topsoil;
      p[klo] = p_0 - hz * r[klo] * gravitational_accel;

      if (klo == 0)
      {
          hse_first_k = 1;

          bool column_converged = false;
          Real hydrostatic_pressure;
          Real p_from_eos;

          for (int iter = 0; iter < solve_max_iter; iter++)
          {
              hydrostatic_pressure = p_0 - hz * r[klo] * gravitational_accel;
              p_from_eos = getPressureFromRhoTheta(r[klo]*pottemp);

              Real A = hydrostatic_pressure - p_from_eos;
              const bool is_final_iter = column_converged;
              column_converged = (std::abs(A) <= newton_pressure_tolerance(p_from_eos));
              if (is_final_iter || (column_converged && A == Real(0)))
              {
                  p[klo] = p_from_eos;
                  break;
              }

              Real dp_drho = getDpDrAtConstTheta(r[klo],pottemp);

              Real drho = A / (dp_drho + hz * gravitational_accel);

              r[klo] = r[klo] + drho;
              p[klo] = getPressureFromRhoTheta(r[klo]*pottemp);
          }

      } else {
          hse_first_k = klo;
          r[klo-1] = r_topsoil;
          p[klo-1] = getPressureFromRhoTheta(r[klo-1]*pottemp);
      }

      for (int k = hse_first_k; k <= khi; k++)
      {
          bool column_converged = false;

          r[k] = r[k-1];

          Real p_from_eos = getPressureFromRhoTheta(r[k]*pottemp);
          Real hydrostatic_pressure;

          for (int iter = 0; iter < solve_max_iter; iter++)
          {
              Real mean_radius = half_value * (r[k-1]+r[k]);
              hydrostatic_pressure = p[k-1] -  dz * mean_radius * gravitational_accel;
              p_from_eos = getPressureFromRhoTheta(r[k]*pottemp);

              Real A = hydrostatic_pressure - p_from_eos;
              const bool is_final_iter = column_converged;
              column_converged = (std::abs(A) <= newton_pressure_tolerance(p_from_eos));
              if (is_final_iter || (column_converged && A == Real(0)))
              {
                  p[k] = p_from_eos;
                  break;
              }

              Real dp_drho = getDpDrAtConstTheta(r[k],pottemp);

              Real drho = A / (dp_drho + half_value * dz * gravitational_accel);

              r[k] = r[k] + drho;
              p[k] = getPressureFromRhoTheta(r[k]*pottemp);
          }

      }
      r[khi+1] = r[khi];
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    void
    init_isentropic_hse_graded_dz (const amrex::Real& r_topsoil,
                                      const amrex::Real& pottemp,
                                      amrex::Real* r,
                                      amrex::Real* p,
                                      const amrex::Real* stretch_dz_ptr,
                                      const amrex::Real& z_domain_bottom,
                                      const int klo, const int khi,
                                      const amrex::Real gravitational_accel)
    {
      int hse_first_k;


      const Real hz = z_domain_bottom + half_value*stretch_dz_ptr[klo];

      r[klo] = r_topsoil;
      p[klo] = p_0 - hz * r[klo] * gravitational_accel;

      if (klo == 0)
      {
          hse_first_k = 1;

          bool column_converged = false;
          Real hydrostatic_pressure;
          Real p_from_eos;

          for (int iter = 0; iter < solve_max_iter; iter++)
          {
              hydrostatic_pressure = p_0 - hz * r[klo] * gravitational_accel;
              p_from_eos = getPressureFromRhoTheta(r[klo]*pottemp);

              Real A = hydrostatic_pressure - p_from_eos;
              const bool is_final_iter = column_converged;
              column_converged = (std::abs(A) <= newton_pressure_tolerance(p_from_eos));
              if (is_final_iter || (column_converged && A == Real(0)))
              {
                  p[klo] = p_from_eos;
                  break;
              }

              Real dp_drho = getDpDrAtConstTheta(r[klo],pottemp);

              Real drho = A / (dp_drho + hz * gravitational_accel);

              r[klo] = r[klo] + drho;
              p[klo] = getPressureFromRhoTheta(r[klo]*pottemp);
          }

      } else {
          hse_first_k = klo;
          r[klo-1] = r_topsoil;
          p[klo-1] = getPressureFromRhoTheta(r[klo-1]*pottemp);
      }

      for (int k = hse_first_k; k <= khi; k++)
      {
          bool column_converged = false;

          r[k] = r[k-1];

          Real p_from_eos = getPressureFromRhoTheta(r[k]*pottemp);
          Real hydrostatic_pressure;

          for (int iter = 0; iter < solve_max_iter; iter++)
          {
              Real  mean_radius = half_value * (r[k-1]+r[k]);
              Real avg_spacing = half_value * (stretch_dz_ptr[k-1] + stretch_dz_ptr[k]);
              hydrostatic_pressure = p[k-1] -  avg_spacing * mean_radius * gravitational_accel;
              p_from_eos = getPressureFromRhoTheta(r[k]*pottemp);

              Real A = hydrostatic_pressure - p_from_eos;
              const bool is_final_iter = column_converged;
              column_converged = (std::abs(A) <= newton_pressure_tolerance(p_from_eos));
              if (is_final_iter || (column_converged && A == Real(0)))
              {
                  p[k] = p_from_eos;
                  break;
              }

              Real dp_drho = getDpDrAtConstTheta(r[k],pottemp);

              Real drho = A / (dp_drho + half_value * avg_spacing * gravitational_accel);

              r[k] = r[k] + drho;
              p[k] = getPressureFromRhoTheta(r[k]*pottemp);
          }

      }
      r[khi+1] = r[khi];
    }


    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    void
    init_isentropic_hse_column (int i,
                                 int j,
                                 const amrex::Real& r_topsoil,
                                 const amrex::Real& pottemp,
                                 amrex::Real* r,
                                 amrex::Real* p,
                                 const amrex::Array4<amrex::Real const> z_cc_field,
                                 const int& klo, const int& khi,
                                 const amrex::Real gravitational_accel)
    {
        int hse_first_k;

        if (klo == 0)  {
            int k0 = 0;

            hse_first_k = 1;

            Real base_height = z_cc_field(i,j,k0);
            r[k0] = r_topsoil;
            p[k0] = p_0 - base_height * r[k0] * gravitational_accel;
            {
                bool column_converged = false;
                Real hydrostatic_pressure;
                Real p_from_eos;

                for (int iter = 0; iter < solve_max_iter; iter++)
                {
                    hydrostatic_pressure = p_0 - base_height * r[k0] * gravitational_accel;
                    p_from_eos = getPressureFromRhoTheta(r[k0]*pottemp);

                    Real A = hydrostatic_pressure - p_from_eos;
                    const bool is_final_iter = column_converged;
                    column_converged = (std::abs(A) <= newton_pressure_tolerance(p_from_eos));
                    if (is_final_iter || (column_converged && A == Real(0)))
                    {
                        p[k0] = p_from_eos;
                        break;
                    }

                    Real dp_drho = getDpDrAtConstTheta(r[k0],pottemp);

                    Real drho = A / (dp_drho + base_height * gravitational_accel);

                    r[k0] = r[k0] + drho;
                    p[k0] = getPressureFromRhoTheta(r[k0]*pottemp);
                }

            }
        } else {
            hse_first_k = klo;
            r[klo-1] = r_topsoil;
            p[klo-1] = getPressureFromRhoTheta(r[klo-1]*pottemp);
        }

         for (int k = hse_first_k; k <= khi; k++)
         {
             bool column_converged = false;

             Real local_height_step = (z_cc_field(i,j,k) - z_cc_field(i,j,k-1));

             r[k] = r[k-1];

             Real p_from_eos = getPressureFromRhoTheta(r[k]*pottemp);
             Real hydrostatic_pressure;

             for (int iter = 0; iter < solve_max_iter; iter++)
             {
                 hydrostatic_pressure = p[k-1] -  local_height_step * half_value * (r[k-1]+r[k]) * gravitational_accel;
                 p_from_eos = getPressureFromRhoTheta(r[k]*pottemp);

                 Real A = hydrostatic_pressure - p_from_eos;
                 const bool is_final_iter = column_converged;
                 column_converged = (std::abs(A) <= newton_pressure_tolerance(p_from_eos));
                 if (is_final_iter || (column_converged && A == Real(0)))
                 {
                     p[k] = p_from_eos;
                     break;
                 }

                 Real dp_drho = getDpDrAtConstTheta(r[k],pottemp);

                 Real drho = A / (dp_drho + half_value * local_height_step * gravitational_accel);

                 r[k] = r[k] + drho;
                 p[k] = getPressureFromRhoTheta(r[k]*pottemp);
             }

        }
    }

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real saturation_pressure_pa (const Real T_b, const SaturationFormula saturation_formula)
{
    Real p_s = atmsim_satvp_water(T_b,saturation_formula);
    return p_s * Real(100.0);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real constant_relative_humidity (const Real p_b, const Real T_b, const SaturationFormula saturation_formula,
                                const int zone_id, const Real norm_height)
{
    if (zone_id > 0) {
        if (zone_id == 1) {
            Real p_s = saturation_pressure_pa(T_b, saturation_formula);
            Real q_s = dry_over_vapor_r*p_s/(p_b - p_s);
            return Real(0.014)/q_s;
        } else if (zone_id == 2) {
            return one - Real(0.75)*std::pow(norm_height,Real(1.25));
        } else {
            return fourth;
        }
    } else {
        return one;
    }
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real mixing_ratio_from_rh (const Real p_b, const Real T_b, const Real RH, const SaturationFormula saturation_formula,
                         int zone_id)
{
    Real p_s = saturation_pressure_pa(T_b,saturation_formula);
    Real p_v = vapor_pressure_from_rh(p_s, RH);
    Real q_v = dry_over_vapor_r*p_v/(p_b - p_v);

    if (zone_id == 1) {
        return Real(0.014);
    } else {
        return q_v;
    }
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real compute_temp_residual_in_zone (const Real T_b, const Real p_b, const Real q_t, const Real equiv_theta,
                                 const SaturationFormula saturation_formula, const int zone_id, const Real norm_height)
{
    Real fac = dry_spheat + liquid_spheat*q_t;
    Real RH  = constant_relative_humidity(p_b, T_b, saturation_formula, zone_id, norm_height);
    Real q_v = mixing_ratio_from_rh(p_b, T_b, RH, saturation_formula, zone_id);
    Real p_s = saturation_pressure_pa(T_b, saturation_formula);
    Real p_v = vapor_pressure_from_rh(p_s, RH);
    Real H = amrex::max(Real(1.e-10), amrex::min(Real(1.0), RH));
    return equiv_theta - T_b*std::pow((p_b - p_v)/p_0, -R_d/fac)
                       *std::exp(-(q_v*R_v/fac)*std::log(H))
                       *std::exp(L_v*q_v/(fac*T_b));
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real temp_from_thetal (const Real p_b, const Real q_t, const Real equiv_theta, const SaturationFormula saturation_formula,
                          const int zone_id, const Real norm_height)
{
    Real T_b = Real(200.0), temp_step;

#ifdef AMREX_USE_FLOAT
    Real eps = Real(1.e-4) * T_b;
#else
    Real eps = Real(1.e-10) * T_b;
#endif
    for (int iter=0; iter<20; iter++)
    {
        Real F         = compute_temp_residual_in_zone(T_b    , p_b, q_t, equiv_theta, saturation_formula, zone_id, norm_height);
        Real F_perturbed = compute_temp_residual_in_zone(T_b+eps, p_b, q_t, equiv_theta, saturation_formula, zone_id, norm_height);
        Real F_derivative   = (F_perturbed - F)/eps;
        temp_step = -F/F_derivative;
        T_b = T_b + temp_step;
    }

    if (std::fabs(temp_step) > TOL * T_b) {
         amrex::Abort("Newton Raphson for temperature could not converge");
    }

    return T_b;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real dewpoint_from_rh (const Real T_b, const Real RH)
{
    Real dewpoint_temp, gamma, T;
    T = T_b - Real(273.15);

    Real b = Real(18.678), c = Real(257.14), d = Real(234.5);
    gamma = std::log(RH*std::exp((b - T/d)*T/(c + T)));

    dewpoint_temp = c*gamma/(b - gamma);

    return dewpoint_temp;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real compute_theta_profile (const Real norm_height, const Real theta_init_val,
                    const Real tropopause_theta, const Real tropopause_height, const Real tropopause_temp)
{
    if(norm_height <= one) {
        return theta_init_val + (tropopause_theta - theta_init_val)*std::pow(norm_height,Real(1.25));
    } else {
        return tropopause_theta*std::exp(GRAVITY_ACCEL/(dry_spheat*tropopause_temp)*tropopause_height*(norm_height - one));
    }
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
void compute_density_state (const Real& pressure, Real& pottemp, Real& rho, Real& q_v, Real& dewpoint_temp, Real& T_b,
                  const Real q_t, const Real equiv_theta, const SaturationFormula saturation_formula, const int zone_id,
                  const Real norm_height, const bool use_theta_for_temp,
                  const Real theta_init_val, const Real tropopause_theta, const Real tropopause_height, const Real tropopause_temp)
{

    if (use_theta_for_temp) {
        pottemp   = compute_theta_profile(norm_height, theta_init_val, tropopause_theta, tropopause_height, tropopause_temp);
        T_b     = getTempFromPressureTheta(pressure, pottemp, dry_r_over_spheat);
    } else {
        T_b     = temp_from_thetal(pressure, q_t, equiv_theta, saturation_formula, zone_id, norm_height);
        pottemp   = getThetaFromTempPressure(T_b, pressure, dry_r_over_spheat);
    }

    Real RH = constant_relative_humidity(pressure, T_b, saturation_formula, zone_id, norm_height);

    q_v     = mixing_ratio_from_rh(pressure, T_b, RH, saturation_formula, zone_id);

    rho     = getRhoFromTempPressure(T_b, pressure, q_v);

    if (use_theta_for_temp) {
        rho *= (one + q_v);
    } else {
        rho *= (one + q_t);
    }

    dewpoint_temp    = dewpoint_from_rh(T_b, RH);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real pressure_residual (const Real& p_k, const Real& p_below, Real &pot_temp_k, Real& air_density_k, Real& vap_level_k,
                Real& dewpoint_temp, Real& T_b, const Real& dz, const Real gravitational_accel, const Real& density_below, const Real q_t,
                const Real equiv_theta, const SaturationFormula saturation_formula,
                const int zone_id, const Real norm_height, const bool use_theta_for_temp,
                const Real theta_init_val, const Real tropopause_theta, const Real tropopause_height, const Real tropopause_temp)
{
    Real F;

    compute_density_state(p_k, pot_temp_k, air_density_k, vap_level_k, dewpoint_temp, T_b, q_t, equiv_theta, saturation_formula, zone_id, norm_height,
                use_theta_for_temp, theta_init_val, tropopause_theta, tropopause_height, tropopause_temp);

    if(density_below == amrex::Real(0))
    {
        F = p_k - p_below + air_density_k*gravitational_accel*dz/two;
    }
    else
    {
        F = p_k - p_below + half_value * (air_density_k + density_below)*gravitational_accel*dz;
    }

    return F;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real advance_pressure_in_zone (Real &p_k, const Real p_below, Real &pot_temp_k, Real& air_density_k, Real& vap_level_k,
                          Real& dewpoint_temp, Real& T_b, const Real dz, const Real gravitational_accel, const Real density_below, const Real q_t,
                          const Real equiv_theta, const SaturationFormula saturation_formula,
                          const int zone_id, const Real norm_height, const bool use_theta_for_temp,
                          const Real theta_init_val, const Real tropopause_theta, const Real tropopause_height, const Real tropopause_temp)
{
    const Real eps = std::sqrt(std::numeric_limits<Real>::epsilon()) * std::abs(p_k);

    bool converged = false;
    for (int iter = 0; iter <= solve_max_iter; iter++)
    {
        Real F         = pressure_residual(p_k      , p_below, pot_temp_k, air_density_k, vap_level_k, dewpoint_temp, T_b, dz, gravitational_accel, density_below,
                                   q_t, equiv_theta, saturation_formula, zone_id, norm_height, use_theta_for_temp,
                                   theta_init_val, tropopause_theta, tropopause_height, tropopause_temp);
        const bool is_final_iter = converged;
        converged = (std::abs(F) <= newton_pressure_tolerance(p_k));
        if (is_final_iter || (converged && F == Real(0)) || iter == solve_max_iter) { break; }

        Real F_perturbed = pressure_residual(p_k+eps, p_below, pot_temp_k, air_density_k, vap_level_k, dewpoint_temp, T_b, dz, gravitational_accel, density_below,
                                   q_t, equiv_theta, saturation_formula, zone_id, norm_height, use_theta_for_temp,
                                   theta_init_val, tropopause_theta, tropopause_height, tropopause_temp);
        Real F_derivative   = (F_perturbed - F)/eps;
        p_k            = p_k - F/F_derivative;
    }

    if (!converged) {
        amrex::Abort("Newton Raphson for pressure could not converge");
    }

    return p_k;
}

template <typename HeightFunc, typename SpacingFunc>
AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
void
init_isentropic_flat_column (Real *pottemp, Real* r, Real* p, Real *q_v,
                                       HeightFunc const& z_cc_field, SpacingFunc const& spacing_fn, const Real gravitational_accel,
                                       const int& khi, const Real q_t,
                                       const Real equiv_theta, const SaturationFormula saturation_formula,
                                       const bool use_theta_for_temp,
                                       const Real tropo_height_first, const Real tropo_height_second,
                                       const Real theta_init_val, const Real tropopause_theta, const Real tropopause_temp)
{
    Real T_b, dewpoint_temp;

    int zone_id = -1;
    Real norm_height = amrex::Real(0);

    p[0] = p_0;
    if (tropo_height_first > amrex::Real(0)) {
        Real z = z_cc_field(0);
        if (z <= tropo_height_first) {
            zone_id = 1;
        } else if (z <= tropo_height_second) {
            zone_id = 2;
        } else {
            zone_id = 3;
        }
        norm_height = z/tropo_height_second;
    }

    advance_pressure_in_zone(p[0], p_0, pottemp[0], r[0], q_v[0], dewpoint_temp, T_b, spacing_fn(0), gravitational_accel, amrex::Real(0), q_t, equiv_theta,
                        saturation_formula, zone_id, norm_height, use_theta_for_temp,
                        theta_init_val, tropopause_theta, tropo_height_second, tropopause_temp);

    for (int k=1; k<=khi; k++)
    {
        p[k] = p[k-1];

        if (tropo_height_first > amrex::Real(0)) {
            Real z = z_cc_field(k);
            if (z <= tropo_height_first) {
                zone_id = 1;
            } else if (z <= tropo_height_second) {
                zone_id = 2;
            } else {
                zone_id = 3;
            }
            norm_height = z/tropo_height_second;
        }

        advance_pressure_in_zone(p[k], p[k-1], pottemp[k], r[k], q_v[k], dewpoint_temp, T_b, spacing_fn(k), gravitational_accel, r[k-1], q_t, equiv_theta,
                            saturation_formula, zone_id, norm_height, use_theta_for_temp,
                            theta_init_val, tropopause_theta, tropo_height_second, tropopause_temp);
    }

    r[khi+1] = r[khi];
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
void
build_hse_flat (Real *pottemp, Real* r, Real* p, Real *q_v,
                                const Real& dz, const Real& z_domain_bottom, const int& khi, const Real q_t,
                                const Real equiv_theta, const SaturationFormula saturation_formula, const Real gravitational_accel,
                                const bool use_theta_for_temp = false,
                                const Real tropo_height_first = -one, const Real tropo_height_second = -one,
                                const Real theta_init_val = amrex::Real(300), const Real tropopause_theta = amrex::Real(300), const Real tropopause_temp = amrex::Real(300))
{
    init_isentropic_flat_column(pottemp, r, p, q_v,
        [=] (int k) { return (k == 0) ? half_value * dz : (k+half_value) * dz; },
        [=] (int k) { return (k == 0) ? two * (z_domain_bottom + half_value * dz) : dz; }, gravitational_accel,
        khi, q_t, equiv_theta, saturation_formula, use_theta_for_temp,
        tropo_height_first, tropo_height_second, theta_init_val, tropopause_theta, tropopause_temp);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
void
build_hse_flat (Real *pottemp, Real* r, Real* p, Real *q_v,
                                const Real* zlev_vec, const int& khi, const Real q_t,
                                const Real equiv_theta, const SaturationFormula saturation_formula, const Real gravitational_accel,
                                const bool use_theta_for_temp = false,
                                const Real tropo_height_first = -one, const Real tropo_height_second = -one,
                                const Real theta_init_val = amrex::Real(300), const Real tropopause_theta = amrex::Real(300), const Real tropopause_temp = amrex::Real(300))
{
    auto z_cc_field = [=] (int k) { return half_value * (zlev_vec[k] + zlev_vec[k+1]) - zlev_vec[0]; };
    init_isentropic_flat_column(pottemp, r, p, q_v,
        z_cc_field,
        [=] (int k) { return (k == 0) ? zlev_vec[0] + zlev_vec[1] : z_cc_field(k) - z_cc_field(k-1); }, gravitational_accel,
        khi, q_t, equiv_theta, saturation_formula, use_theta_for_temp,
        tropo_height_first, tropo_height_second, theta_init_val, tropopause_theta, tropopause_temp);
}

}

#endif
