#include <iomanip>
#include "AtmSim_Constants.H"

#include "ATMSIM.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_MoistUtils.H"

using namespace amrex;

void
ATMSIM::dump_1D_profiles_stag (double time)
{
    BL_PROFILE("ATMSIM::dump_1D_profiles_stag()");

    int profile_field_width = 14;
    int profile_field_digits = 9;
    int profile_time_digits = 13;


    if (NumDataLogs() > 1)
    {
        Gpu::HostVector<Real> level_mean_u, level_mean_v, level_mean_w;
        Gpu::HostVector<Real> level_mean_air_density, level_mean_theta, horiz_mean_sgs_energy, horiz_mean_vert_mom_diff, horiz_mean_vert_heat_diff;
        Gpu::HostVector<Real> level_mean_vapor, level_mean_cloud, level_mean_rain, level_mean_w_vapor_flux, level_mean_w_cloud_flux, level_mean_w_rain_flux, level_mean_ice, level_mean_snow, level_mean_graupel;
        Gpu::HostVector<Real> level_mean_w_vtheta_flux, level_mean_vtheta;
        Gpu::HostVector<Real> level_mean_u_theta_flux, level_mean_v_theta_flux, level_mean_w_theta_flux, level_mean_theta_variance;
        Gpu::HostVector<Real> level_mean_u_variance, level_mean_u_v_cov, level_mean_u_w_cov, level_mean_v_variance, level_mean_v_w_cov, level_mean_w_variance;
        Gpu::HostVector<Real> h_avg_kinetic_flux_u, h_avg_kinetic_flux_v, h_avg_kinetic_flux_w;
        Gpu::HostVector<Real> horiz_mean_pressure, horiz_mean_pressure_flux_x, horiz_mean_pressure_flux_y, horiz_mean_pressure_flux_z;
        Gpu::HostVector<Real> level_mean_stress11, level_mean_stress12, level_mean_stress13, level_mean_stress22, level_mean_stress23, level_mean_stress33;
        Gpu::HostVector<Real> h_avg_subgrid_heat_flux, h_avg_subgrid_q1_flux, h_avg_subgrid_q2_flux, h_avg_subgrid_dissipation;


        Gpu::HostVector<Real> level_mean_temperature_tendency, level_mean_moisture_tendency, level_mean_subsidence, level_mean_temp_nudge, level_mean_moisture_nudge, level_mean_u_nudge, level_mean_v_nudge;
        Gpu::HostVector<Real> level_mean_theta_tendency, level_mean_moist_heat_tendency, level_mean_vtheta_tendency, level_mean_vapor_tendency, level_mean_cloud_vtendency;
        {
            compute_diag_profiles_stag(time,
                                      level_mean_u, level_mean_v, level_mean_w,
                                      level_mean_air_density, level_mean_theta, horiz_mean_sgs_energy,
                                      horiz_mean_vert_mom_diff, horiz_mean_vert_heat_diff,
                                      level_mean_vapor, level_mean_cloud, level_mean_rain,
                                      level_mean_w_vapor_flux, level_mean_w_cloud_flux, level_mean_w_rain_flux,
                                      level_mean_ice, level_mean_snow, level_mean_graupel,
                                      level_mean_u_variance, level_mean_u_v_cov, level_mean_u_w_cov, level_mean_v_variance, level_mean_v_w_cov, level_mean_w_variance,
                                      level_mean_u_theta_flux, level_mean_v_theta_flux, level_mean_w_theta_flux, level_mean_theta_variance,
                                      h_avg_kinetic_flux_u, h_avg_kinetic_flux_v, h_avg_kinetic_flux_w,
                                      horiz_mean_pressure, horiz_mean_pressure_flux_x, horiz_mean_pressure_flux_y, horiz_mean_pressure_flux_z,
                                      level_mean_w_vtheta_flux, level_mean_vtheta);
        }

        const bool stress_present = (Tau[0][StressIndex::stress_xx] != nullptr);

        if (NumDataLogs() > 3 && time > zero && stress_present) {
            compute_stress_profiles_stag(level_mean_stress11, level_mean_stress12, level_mean_stress13,
                                        level_mean_stress22, level_mean_stress23, level_mean_stress33,
                                        h_avg_subgrid_heat_flux, h_avg_subgrid_q1_flux, h_avg_subgrid_q2_flux,
                                        h_avg_subgrid_dissipation);
        }

        if (NumDataLogs() > 4 && time > 0.) {
            compute_tendency_profiles_stag(level_mean_temperature_tendency, level_mean_moisture_tendency, level_mean_subsidence,
                                         level_mean_theta_tendency, level_mean_moist_heat_tendency, level_mean_vtheta_tendency,
                                         level_mean_vapor_tendency, level_mean_cloud_vtendency, level_mean_temp_nudge,
                                         level_mean_moisture_nudge, level_mean_u_nudge, level_mean_v_nudge);
        }

        int unstaggered_size =  level_mean_w.size() - 1;

        auto const& dx = geom[0].CellSizeArray();
        if (ParallelDescriptor::IOProcessor()) {
            if (NumDataLogs() > 1) {
                std::ostream& profile_log1 = DataLog(1);
                if (profile_log1.good()) {
                  for (int k = 0; k < unstaggered_size; k++) {
                      Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][k] : geom[0].ProbLo(2) + k * dx[2];
                      profile_log1 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                                << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                                << level_mean_u[k]   << " " << level_mean_v[k]   << " " << level_mean_w[k]     << " "
                                << level_mean_air_density[k] << " " << level_mean_theta[k]  << " " << horiz_mean_sgs_energy[k] << " "
                                << horiz_mean_vert_mom_diff[k] << " " << horiz_mean_vert_heat_diff[k] << " "
                                << level_mean_vapor[k]  << " " << level_mean_cloud[k]  << " " << level_mean_rain[k]    << " "
                                << level_mean_ice[k]  << " " << level_mean_snow[k]  << " " << level_mean_graupel[k]
                                << std::endl;
                  }
                  Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][unstaggered_size] : geom[0].ProbLo(2) + unstaggered_size * dx[2];
                  profile_log1 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                            << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                            << 0 << " " << 0 << " " << level_mean_w[unstaggered_size] << " "
                            << 0 << " " << 0 << " " << 0 << " "
                            << 0 << " " << 0 << " "
                            << 0 << " " << 0 << " " << 0 << " "
                            << 0 << " " << 0 << " " << 0
                            << std::endl;
                }
            }

            if (NumDataLogs() > 2) {
                std::ostream& profile_log2 = DataLog(2);
                if (profile_log2.good()) {
                  Real z_vel_cc  = level_mean_w[1] / 2;
                  Real uw_cell = level_mean_u_w_cov[1] / 2;
                  Real vw_cell = level_mean_v_w_cov[1] / 2;
                  Real ww_cell = level_mean_w_variance[1] / 2;
                  profile_log2 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                            << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << 0 << " "
                            << level_mean_u_variance[0]   - level_mean_u[0]*level_mean_u[0]   << " "
                            << level_mean_u_v_cov[0]   - level_mean_u[0]*level_mean_v[0]   << " "
                            << 0                                       << " "
                            << level_mean_v_variance[0]   - level_mean_v[0]*level_mean_v[0]   << " "
                            << 0                                       << " "
                            << 0                                       << " "
                            << level_mean_u_theta_flux[0]  - level_mean_u[0]*level_mean_theta[0]  << " "
                            << level_mean_v_theta_flux[0]  - level_mean_v[0]*level_mean_theta[0]  << " "
                            << 0                                       << " "
                            << level_mean_theta_variance[0] - level_mean_theta[0]*level_mean_theta[0] << " "
                            << h_avg_kinetic_flux_u[0]
                             - (level_mean_u_variance[0] + level_mean_v_variance[0] + ww_cell)*level_mean_u[0]
                             - 2*(level_mean_u[0]*level_mean_u_variance[0] + level_mean_v[0]*level_mean_u_v_cov[0] + z_vel_cc*uw_cell)
                             + 2*(level_mean_u[0]*level_mean_u[0] + level_mean_v[0]*level_mean_v[0] + z_vel_cc*z_vel_cc)*level_mean_u[0]
                               << " "
                            << h_avg_kinetic_flux_v[0]
                             - (level_mean_u_variance[0] + level_mean_v_variance[0] + ww_cell)*level_mean_v[0]
                             - 2*(level_mean_u[0]*level_mean_u_v_cov[0] + level_mean_v[0]*level_mean_v_variance[0] + z_vel_cc*vw_cell)
                             + 2*(level_mean_u[0]*level_mean_u[0] + level_mean_v[0]*level_mean_v[0] + z_vel_cc*z_vel_cc)*level_mean_v[0]
                               << " "
                            << 0 << " "
                            << horiz_mean_pressure_flux_x[0]   - horiz_mean_pressure[0]*level_mean_u[0]   << " "
                            << horiz_mean_pressure_flux_y[0]   - horiz_mean_pressure[0]*level_mean_v[0]   << " "
                            << 0                                       << " "
                            << 0                                       << " "
                            << 0                                       << " "
                            << 0                                       << " "
                            << 0
                            << std::endl;

                  for (int k = 1; k < unstaggered_size; k++) {
                      Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][k] : geom[0].ProbLo(2) + k * dx[2];
                      Real uface  = half_value*(level_mean_u[k]  + level_mean_u[k-1]);
                      Real v_face_mid  = half_value*(level_mean_v[k]  + level_mean_v[k-1]);
                      Real th_face_val = half_value*(level_mean_theta[k] + level_mean_theta[k-1]);
                      Real pressure_face  = half_value*(horiz_mean_pressure[k]  + horiz_mean_pressure[k-1]);
                      Real vap_face_val = half_value*(level_mean_vapor[k] + level_mean_vapor[k-1]);
                      Real cloud_water_face = half_value*(level_mean_cloud[k] + level_mean_cloud[k-1]);
                      Real rain_water_face = half_value*(level_mean_rain[k] + level_mean_rain[k-1]);
                      Real u_squared_face = half_value*(level_mean_u_variance[k] + level_mean_u_variance[k-1]);
                      Real v_squared_face = half_value*(level_mean_v_variance[k] + level_mean_v_variance[k-1]);
                      Real thv_face_val = half_value*(level_mean_vtheta[k] + level_mean_vtheta[k-1]);
                      z_vel_cc   = half_value*(level_mean_w[k]  + level_mean_w[k+1]);
                      uw_cell  = half_value*(level_mean_u_w_cov[k] + level_mean_u_w_cov[k+1]);
                      vw_cell  = half_value*(level_mean_v_w_cov[k] + level_mean_v_w_cov[k+1]);
                      ww_cell  = half_value*(level_mean_w_variance[k] + level_mean_w_variance[k+1]);
                      profile_log2 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                                << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                                << level_mean_u_variance[k]   - level_mean_u[k]*level_mean_u[k]   << " "
                                << level_mean_u_v_cov[k]   - level_mean_u[k]*level_mean_v[k]   << " "
                                << level_mean_u_w_cov[k]   -      uface*level_mean_w[k]   << " "
                                << level_mean_v_variance[k]   - level_mean_v[k]*level_mean_v[k]   << " "
                                << level_mean_v_w_cov[k]   -      v_face_mid*level_mean_w[k]   << " "
                                << level_mean_w_variance[k]   - level_mean_w[k]*level_mean_w[k]   << " "
                                << level_mean_u_theta_flux[k]  - level_mean_u[k]*level_mean_theta[k]  << " "
                                << level_mean_v_theta_flux[k]  - level_mean_v[k]*level_mean_theta[k]  << " "
                                << level_mean_w_theta_flux[k]  - level_mean_w[k]*th_face_val       << " "
                                << level_mean_theta_variance[k] - level_mean_theta[k]*level_mean_theta[k] << " "
                                << h_avg_kinetic_flux_u[k]
                                 - (level_mean_u_variance[k] + level_mean_v_variance[k] + ww_cell)*level_mean_u[k]
                                 - 2*(level_mean_u[k]*level_mean_u_variance[k] + level_mean_v[k]*level_mean_u_v_cov[k] + z_vel_cc*uw_cell)
                                 + 2*(level_mean_u[k]*level_mean_u[k] + level_mean_v[k]*level_mean_v[k] + z_vel_cc*z_vel_cc)*level_mean_u[k]
                                   << " "
                                << h_avg_kinetic_flux_v[k]
                                 - (level_mean_u_variance[k] + level_mean_v_variance[k] + ww_cell)*level_mean_v[k]
                                 - 2*(level_mean_u[k]*level_mean_u_v_cov[k] + level_mean_v[k]*level_mean_v_variance[k] + z_vel_cc*vw_cell)
                                 + 2*(level_mean_u[k]*level_mean_u[k] + level_mean_v[k]*level_mean_v[k] + z_vel_cc*z_vel_cc)*level_mean_v[k]
                                   << " "
                                << h_avg_kinetic_flux_w[k]
                                 - (u_squared_face + v_squared_face + level_mean_w_variance[k])*level_mean_w[k]
                                 - 2*(uface*level_mean_u_w_cov[k] + v_face_mid*level_mean_v_w_cov[k] + level_mean_w[k]*level_mean_w_variance[k])
                                 + 2*(uface*uface + v_face_mid*v_face_mid + level_mean_w[k]*level_mean_w[k])*level_mean_w[k]
                                   << " "
                                << horiz_mean_pressure_flux_x[k]   - horiz_mean_pressure[k]*level_mean_u[k]   << " "
                                << horiz_mean_pressure_flux_y[k]   - horiz_mean_pressure[k]*level_mean_v[k]   << " "
                                << horiz_mean_pressure_flux_z[k]   -      pressure_face*level_mean_w[k]   << " "
                                << level_mean_w_vapor_flux[k]  -     vap_face_val*level_mean_w[k]   << " "
                                << level_mean_w_cloud_flux[k]  -     cloud_water_face*level_mean_w[k]   << " "
                                << level_mean_w_rain_flux[k]  -     rain_water_face*level_mean_w[k]   << " "
                                << level_mean_w_vtheta_flux[k] -    thv_face_val*level_mean_w[k]
                                << std::endl;
                  }

                  const int k = unstaggered_size;
                  Real uface  = Real(1.5)*level_mean_u[k-1]  - half_value*level_mean_u[k-2];
                  Real v_face_mid  = Real(1.5)*level_mean_v[k-1]  - half_value*level_mean_v[k-2];
                  Real th_face_val = Real(1.5)*level_mean_theta[k-1] - half_value*level_mean_theta[k-2];
                  Real pressure_face  = Real(1.5)*horiz_mean_pressure[k-1]  - half_value*horiz_mean_pressure[k-2];
                  Real vap_face_val = Real(1.5)*level_mean_vapor[k-1] - half_value*level_mean_vapor[k-2];
                  Real cloud_water_face = Real(1.5)*level_mean_cloud[k-1] - half_value*level_mean_cloud[k-2];
                  Real rain_water_face = Real(1.5)*level_mean_rain[k-1] - half_value*level_mean_rain[k-2];
                  Real u_squared_face = Real(1.5)*level_mean_u_variance[k-1] - half_value*level_mean_u_variance[k-2];
                  Real v_squared_face = Real(1.5)*level_mean_v_variance[k-1] - half_value*level_mean_v_variance[k-2];
                  Real thv_face_val = Real(1.5)*level_mean_vtheta[k-1] - half_value*level_mean_vtheta[k-2];
                  Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][unstaggered_size] : geom[0].ProbLo(2) + unstaggered_size * dx[2];
                  profile_log2 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                            << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                            << 0                                     << " "
                            << 0                                     << " "
                            << level_mean_u_w_cov[k]   -      uface*level_mean_w[k] << " "
                            << 0                                     << " "
                            << level_mean_v_w_cov[k]   -      v_face_mid*level_mean_w[k] << " "
                            << level_mean_w_variance[k]   - level_mean_w[k]*level_mean_w[k] << " "
                            << 0                                     << " "
                            << 0                                     << " "
                            << level_mean_w_theta_flux[k]  -     th_face_val*level_mean_w[k] << " "
                            << 0                                     << " "
                            << 0                                     << " "
                            << 0                                     << " "
                            << h_avg_kinetic_flux_w[k]
                             - (u_squared_face + v_squared_face + level_mean_w_variance[k])*level_mean_w[k]
                             - 2*(uface*level_mean_u_w_cov[k] + v_face_mid*level_mean_v_w_cov[k] + level_mean_w[k]*level_mean_w_variance[k])
                             + 2*(uface*uface + v_face_mid*v_face_mid + level_mean_w[k]*level_mean_w[k])*level_mean_w[k]
                               << " "
                            << 0                                     << " "
                            << 0                                     << " "
                            << horiz_mean_pressure_flux_z[k]   -      pressure_face*level_mean_w[k] << " "
                            << level_mean_w_vapor_flux[k]  -     vap_face_val*level_mean_w[k] << " "
                            << level_mean_w_cloud_flux[k]  -     cloud_water_face*level_mean_w[k] << " "
                            << level_mean_w_rain_flux[k]  -     rain_water_face*level_mean_w[k] << " "
                            << level_mean_w_vtheta_flux[k] -    thv_face_val*level_mean_w[k]
                            << std::endl;
                }
            }

            if (NumDataLogs() > 3 && time > zero && stress_present) {
                std::ostream& profile_log3 = DataLog(3);
                if (profile_log3.good()) {
                  for (int k = 0; k < unstaggered_size; k++) {
                      Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][k] : geom[0].ProbLo(2) + k * dx[2];
                      profile_log3 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                                << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                                << level_mean_stress11[k]  << " " << level_mean_stress12[k] << " " << level_mean_stress13[k] << " "
                                << level_mean_stress22[k]  << " " << level_mean_stress23[k] << " " << level_mean_stress33[k] << " "
                                << h_avg_subgrid_heat_flux[k] << " "
                                << h_avg_subgrid_q1_flux[k] << " " << h_avg_subgrid_q2_flux[k] << " "
                                << h_avg_subgrid_dissipation[k]
                                << std::endl;
                  }
                  Real MissingVal = zero;
                  Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][unstaggered_size] : geom[0].ProbLo(2) + unstaggered_size * dx[2];
                  profile_log3 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                            << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                            << MissingVal << " " << MissingVal << " " << level_mean_stress13[unstaggered_size] << " "
                            << MissingVal << " " << level_mean_stress23[unstaggered_size] << " " << MissingVal << " "
                            << h_avg_subgrid_heat_flux[unstaggered_size] << " "
                            << h_avg_subgrid_q1_flux[unstaggered_size] << " " << h_avg_subgrid_q2_flux[unstaggered_size] << " "
                            << MissingVal
                            << std::endl;
                }
            }

            if (NumDataLogs() > 4 && time > 0.) {
                std::ostream& profile_log4 = DataLog(4);
                if (profile_log4.good()) {
                    for (int k = 0; k < unstaggered_size; k++) {
                        Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][k] : geom[0].ProbLo(2) + k * dx[2];
                        profile_log4 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                                  << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                                  << level_mean_temperature_tendency[k]  << " " << level_mean_moisture_tendency[k]   << " " << level_mean_subsidence[k]   << " "
                                  << level_mean_theta_tendency[k] << " " << level_mean_moist_heat_tendency[k]  << " " << level_mean_vtheta_tendency[k] << " "
                                  << level_mean_vapor_tendency[k] << " " << level_mean_cloud_vtendency[k] << " " << level_mean_temp_nudge[k] << " "
                                  << level_mean_moisture_nudge[k] << " " << level_mean_u_nudge[k]  << " " << level_mean_v_nudge[k]
                                  << std::endl;
                  }
                  Real MissingVal = zero;
                  Real z = (level_heights_stag[0].size() > 1) ? level_heights_stag[0][unstaggered_size] : geom[0].ProbLo(2) + unstaggered_size * dx[2];
                  profile_log4 << std::setw(profile_field_width) << std::setprecision(profile_time_digits) << time << " "
                            << std::setw(profile_field_width) << std::setprecision(profile_field_digits) << z << " "
                            << MissingVal << " " << MissingVal << " " << MissingVal << " "
                            << MissingVal << " " << MissingVal << " " << MissingVal << " "
                            << MissingVal << " " << MissingVal << " " << MissingVal << " "
                            << MissingVal << " " << MissingVal << " " << MissingVal
                            << std::endl;
                }
            }
        }
    }
}

void
ATMSIM::compute_diag_profiles_stag (double  ,
                                Gpu::HostVector<Real>& level_mean_u   , Gpu::HostVector<Real>& level_mean_v  , Gpu::HostVector<Real>& level_mean_w,
                                Gpu::HostVector<Real>& level_mean_air_density , Gpu::HostVector<Real>& level_mean_theta , Gpu::HostVector<Real>& horiz_mean_sgs_energy,
                                Gpu::HostVector<Real>& horiz_mean_vert_mom_diff , Gpu::HostVector<Real>& horiz_mean_vert_heat_diff,
                                Gpu::HostVector<Real>& level_mean_vapor  , Gpu::HostVector<Real>& level_mean_cloud , Gpu::HostVector<Real>& level_mean_rain,
                                Gpu::HostVector<Real>& level_mean_w_vapor_flux , Gpu::HostVector<Real>& level_mean_w_cloud_flux, Gpu::HostVector<Real>& level_mean_w_rain_flux,
                                Gpu::HostVector<Real>& level_mean_ice  , Gpu::HostVector<Real>& level_mean_snow , Gpu::HostVector<Real>& level_mean_graupel,
                                Gpu::HostVector<Real>& level_mean_u_variance  , Gpu::HostVector<Real>& level_mean_u_v_cov , Gpu::HostVector<Real>& level_mean_u_w_cov,
                                Gpu::HostVector<Real>& level_mean_v_variance  , Gpu::HostVector<Real>& level_mean_v_w_cov , Gpu::HostVector<Real>& level_mean_w_variance,
                                Gpu::HostVector<Real>& level_mean_u_theta_flux , Gpu::HostVector<Real>& level_mean_v_theta_flux, Gpu::HostVector<Real>& level_mean_w_theta_flux,
                                Gpu::HostVector<Real>& level_mean_theta_variance,
                                Gpu::HostVector<Real>& h_avg_kinetic_flux_u, Gpu::HostVector<Real>& h_avg_kinetic_flux_v, Gpu::HostVector<Real>& h_avg_kinetic_flux_w,
                                Gpu::HostVector<Real>& horiz_mean_pressure,
                                Gpu::HostVector<Real>& horiz_mean_pressure_flux_x  , Gpu::HostVector<Real>& horiz_mean_pressure_flux_y , Gpu::HostVector<Real>& horiz_mean_pressure_flux_z,
                                Gpu::HostVector<Real>& level_mean_w_vtheta_flux,
                                Gpu::HostVector<Real>& level_mean_vtheta)
{
    int lev = 0;

    bool l_use_eddy_visc = solveConfig.turbSettings[lev].use_eddy_diffusivity;
    bool tke_enabled    = solveConfig.turbSettings[lev].has_tke_field;
    MultiFab mf_out(grids[lev], dmap[lev], 23, 0);

    MultiFab mf_out_staggered(convert(grids[lev], IntVect(0,0,1)), dmap[lev], 10, 0);

    MultiFab mf_velocity(grids[lev], dmap[lev], 2, 0);

    MultiFab  x_vel_cc(mf_velocity, make_alias, 0, 1);
    MultiFab  y_vel_cc(mf_velocity, make_alias, 1, 1);
    MultiFab  wfield_cap(vars_next[lev][Vars::zvel], make_alias, 0, 1);

    int vert_axis = 2;
    auto domain = geom[0].Domain();
    Box staggered_domain = domain;
    staggered_domain.convert(IntVect(0,0,1));

    int nvars = vars_next[lev][Vars::cons].nComp();
    MultiFab mf_conserved(vars_next[lev][Vars::cons], make_alias, 0, nvars);

    MultiFab hydrostatic_pressure (background_state[lev], make_alias, ReferenceProfile::pbase_comp, 1);

    bool moisture_active = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const MultiFab* eta_field_ptr = nullptr;
    const bool native_shoc_diag_ready =
        solveConfig.turbSettings[lev].uses_native_closure() &&
        shoc_level_drivers[lev] &&
        shoc_level_drivers[lev]->provides_diag_fields();
    if (l_use_eddy_visc) {
        if (native_shoc_diag_ready) {
            eta_field_ptr = &shoc_level_drivers[lev]->native_diag_mf();
        } else
        {
            eta_field_ptr = turbDiffusivity_lev[lev].get();
        }
    }

    for ( MFIter mfi(mf_conserved,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& patch_arr = mf_out.array(mfi);
        const Array4<Real>& fab_arr_staggered = mf_out_staggered.array(mfi);
        const Array4<Real>& u_comp_view = vars_next[lev][Vars::xvel].array(mfi);
        const Array4<Real>& v_comp_view = vars_next[lev][Vars::yvel].array(mfi);
        const Array4<Real>& u_cell_arr =  x_vel_cc.array(mfi);
        const Array4<Real>& v_cell_arr =  y_vel_cc.array(mfi);
        const Array4<Real>& w_face_arr =  wfield_cap.array(mfi);
        const Array4<Real>& cell_state_arr = mf_conserved.array(mfi);
        const Array4<Real>&   ref_pressure_arr = hydrostatic_pressure.array(mfi);
        const Array4<const Real>& eddy_diff_arr = (eta_field_ptr) ? eta_field_ptr->const_array(mfi) :
                                                        Array4<const Real>{};

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            u_cell_arr(i,j,k) = half_value * (u_comp_view(i,j,k) + u_comp_view(i+1,j  ,k));
            v_cell_arr(i,j,k) = half_value * (v_comp_view(i,j,k) + v_comp_view(i  ,j+1,k));

            Real pottemp = cell_state_arr(i,j,k,RhoPotTemp_comp) / cell_state_arr(i,j,k,ConsDensity_comp);
            patch_arr(i, j, k, 0) = cell_state_arr(i,j,k,ConsDensity_comp);
            patch_arr(i, j, k, 1) = pottemp;
            Real subgrid_ke = zero;
            if (tke_enabled) {
                subgrid_ke = cell_state_arr(i,j,k,RhoTurbEnergy_comp) / cell_state_arr(i,j,k,ConsDensity_comp);
            }
            patch_arr(i, j, k, 2) = subgrid_ke;
            if (l_use_eddy_visc) {
                patch_arr(i, j, k, 3) = eddy_diff_arr(i,j,k,EddyCoeffIds::Viscosity_v);
                patch_arr(i, j, k, 4) = eddy_diff_arr(i,j,k,EddyCoeffIds::PotTemp_v);
            } else {
                patch_arr(i, j, k, 3) = zero;
                patch_arr(i, j, k, 4) = zero;
            }
            patch_arr(i, j, k, 5) = u_cell_arr(i,j,k) * u_cell_arr(i,j,k);
            patch_arr(i, j, k, 6) = u_cell_arr(i,j,k) * v_cell_arr(i,j,k);
            patch_arr(i, j, k, 7) = v_cell_arr(i,j,k) * v_cell_arr(i,j,k);
            patch_arr(i, j, k, 8) = u_cell_arr(i,j,k) * pottemp;
            patch_arr(i, j, k, 9) = v_cell_arr(i,j,k) * pottemp;
            patch_arr(i, j, k,10) = pottemp * pottemp;
            patch_arr(i, j, k,22) = pottemp;

            Real wcc = half_value * (w_face_arr(i,j,k) + w_face_arr(i,j,k+1));

            Real vel_sq_sum = patch_arr(i,j,k,5) + patch_arr(i,j,k,7) + wcc*wcc;
            patch_arr(i, j, k,11) = vel_sq_sum * u_cell_arr(i,j,k);
            patch_arr(i, j, k,12) = vel_sq_sum * v_cell_arr(i,j,k);

            if (!moisture_active) {
                Real p = getPressureFromRhoTheta(cell_state_arr(i, j, k, RhoPotTemp_comp));
                p -= ref_pressure_arr(i,j,k);
                patch_arr(i, j, k,13) = p;
                patch_arr(i, j, k,14) = p * u_cell_arr(i,j,k);
                patch_arr(i, j, k,15) = p * v_cell_arr(i,j,k);
                patch_arr(i, j, k,16) = zero;
                patch_arr(i, j, k,17) = zero;
                patch_arr(i, j, k,18) = zero;
                patch_arr(i, j, k,19) = zero;
                patch_arr(i, j, k,20) = zero;
                patch_arr(i, j, k,21) = zero;
            }
        });

        const Box& zbx = mfi.tilebox(IntVect(0,0,1));
        ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Real uface = fourth * ( u_comp_view(i  ,j,k) + u_comp_view(i  ,j,k-1)
                                + u_comp_view(i+1,j,k) + u_comp_view(i+1,j,k-1));
            Real v_face_mid = fourth * ( v_comp_view(i,j  ,k) + v_comp_view(i,j  ,k-1)
                                + v_comp_view(i,j+1,k) + v_comp_view(i,j+1,k-1));
            Real theta_lowest = cell_state_arr(i,j,k  ,RhoPotTemp_comp) / cell_state_arr(i,j,k  ,ConsDensity_comp);
            Real theta_lower = cell_state_arr(i,j,k-1,RhoPotTemp_comp) / cell_state_arr(i,j,k-1,ConsDensity_comp);
            Real th_face_val = half_value*(theta_lowest + theta_lower);
            fab_arr_staggered(i,j,k,0) =           uface * w_face_arr(i,j,k);
            fab_arr_staggered(i,j,k,1) =           v_face_mid * w_face_arr(i,j,k);
            fab_arr_staggered(i,j,k,2) = w_face_arr(i,j,k) * w_face_arr(i,j,k);
            fab_arr_staggered(i,j,k,3) =          th_face_val * w_face_arr(i,j,k);
            Real vel_sq_sum = uface*uface + v_face_mid*v_face_mid + fab_arr_staggered(i,j,k,2);
            fab_arr_staggered(i,j,k,4) = vel_sq_sum * w_face_arr(i,j,k);
            if (!moisture_active) {
                Real p0 = getPressureFromRhoTheta(cell_state_arr(i, j, k  , RhoPotTemp_comp)) - ref_pressure_arr(i,j,k  );
                Real p1 = getPressureFromRhoTheta(cell_state_arr(i, j, k-1, RhoPotTemp_comp)) - ref_pressure_arr(i,j,k-1);
                Real pressure_face = half_value * (p0 + p1);
                fab_arr_staggered(i,j,k,5) = pressure_face * w_face_arr(i,j,k);
                fab_arr_staggered(i,j,k,6) = zero;
                fab_arr_staggered(i,j,k,7) = zero;
                fab_arr_staggered(i,j,k,8) = zero;
                fab_arr_staggered(i,j,k,9) = th_face_val * w_face_arr(i,j,k);
            }
        });

    }

    if (moisture_active)
    {
        for ( MFIter mfi(mf_conserved,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& patch_arr  = mf_out.array(mfi);
            const Array4<Real>& fab_arr_staggered  = mf_out_staggered.array(mfi);
            const Array4<Real>& cell_state_arr = mf_conserved.array(mfi);
            const Array4<Real>& u_cell_arr =  x_vel_cc.array(mfi);
            const Array4<Real>& v_cell_arr =  y_vel_cc.array(mfi);
            const Array4<Real>& w_face_arr =  wfield_cap.array(mfi);
            const Array4<Real>&   ref_pressure_arr = hydrostatic_pressure.array(mfi);

            int cons_vapor_comp = solveConfig.humid_indices.qv;
            int cons_cloud_comp = solveConfig.humid_indices.qc;
            int rain_rho_comp = solveConfig.humid_indices.qr;
            int cons_ice_comp = solveConfig.humid_indices.qi;
            int cons_snow_comp = solveConfig.humid_indices.qs;
            int cons_graupel_comp = solveConfig.humid_indices.qg;
            AMREX_ALWAYS_ASSERT( (cons_vapor_comp > -1) && (cons_cloud_comp > -1) );
            const MoistureSlots humid_indices = solveConfig.humid_indices;

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                Real qv = cell_state_arr(i,j,k,cons_vapor_comp) / cell_state_arr(i,j,k,ConsDensity_comp);
                Real qc = cell_state_arr(i,j,k,cons_cloud_comp) / cell_state_arr(i,j,k,ConsDensity_comp);
                Real qr = (rain_rho_comp > -1) ?  cell_state_arr(i,j,k,rain_rho_comp) / cell_state_arr(i,j,k,ConsDensity_comp) :
                                               zero;
                Real p = getPressureFromRhoTheta(cell_state_arr(i, j, k, RhoPotTemp_comp), qv);

                p -= ref_pressure_arr(i,j,k);
                patch_arr(i, j, k,13) = p;
                patch_arr(i, j, k,14) = p * u_cell_arr(i,j,k);
                patch_arr(i, j, k,15) = p * v_cell_arr(i,j,k);
                patch_arr(i, j, k,16) = qv;
                patch_arr(i, j, k,17) = qc;
                patch_arr(i, j, k,18) = qr;
                patch_arr(i, j, k,19) = (cons_ice_comp > -1) ?
                    cell_state_arr(i,j,k,cons_ice_comp) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                patch_arr(i, j, k,20) = (cons_snow_comp > -1) ?
                    cell_state_arr(i,j,k,cons_snow_comp) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                patch_arr(i, j, k,21) = (cons_graupel_comp > -1) ?
                    cell_state_arr(i,j,k,cons_graupel_comp) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                patch_arr(i, j, k,22) = CellVirtualTheta(i, j, k, cell_state_arr, humid_indices);
            });

            const Box& zbx = mfi.tilebox(IntVect(0,0,1));
            ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                Real qv0 = cell_state_arr(i,j,k  ,cons_vapor_comp) / cell_state_arr(i,j,k  ,ConsDensity_comp);
                Real qv1 = cell_state_arr(i,j,k-1,cons_vapor_comp) / cell_state_arr(i,j,k-1,ConsDensity_comp);
                Real qc0 = cell_state_arr(i,j,k  ,cons_cloud_comp) / cell_state_arr(i,j,k  ,ConsDensity_comp);
                Real qc1 = cell_state_arr(i,j,k-1,cons_cloud_comp) / cell_state_arr(i,j,k-1,ConsDensity_comp);
                Real qr0 = (rain_rho_comp > -1) ? cell_state_arr(i,j,k  ,rain_rho_comp) / cell_state_arr(i,j,k  ,ConsDensity_comp) :
                                               zero;
                Real qr1 = (rain_rho_comp > -1) ? cell_state_arr(i,j,k-1,rain_rho_comp) / cell_state_arr(i,j,k-1,ConsDensity_comp) :
                                               zero;
                Real vap_face_val = half_value * (qv0 + qv1);
                Real cloud_water_face = half_value * (qc0 + qc1);
                Real rain_water_face = half_value * (qr0 + qr1);

                Real p0 = getPressureFromRhoTheta(cell_state_arr(i, j, k  , RhoPotTemp_comp), qv0) - ref_pressure_arr(i,j,k  );
                Real p1 = getPressureFromRhoTheta(cell_state_arr(i, j, k-1, RhoPotTemp_comp), qv1) - ref_pressure_arr(i,j,k-1);
                Real pressure_face = half_value * (p0 + p1);

                Real thv = half_value * (CellVirtualTheta(i, j, k  , cell_state_arr, humid_indices)
                                   + CellVirtualTheta(i, j, k-1, cell_state_arr, humid_indices));

                fab_arr_staggered(i,j,k,5) = pressure_face  * w_face_arr(i,j,k);
                fab_arr_staggered(i,j,k,6) = vap_face_val * w_face_arr(i,j,k);
                fab_arr_staggered(i,j,k,7) = cloud_water_face * w_face_arr(i,j,k);
                fab_arr_staggered(i,j,k,8) = rain_water_face * w_face_arr(i,j,k);
                fab_arr_staggered(i,j,k,9) = thv    * w_face_arr(i,j,k);
            });
        }
    }

    level_mean_u = sumToLine(x_vel_cc,0,1,     domain,vert_axis);
    level_mean_v = sumToLine(y_vel_cc,0,1,     domain,vert_axis);
    level_mean_w = sumToLine(wfield_cap,0,1,staggered_domain,vert_axis);

    level_mean_air_density   = sumToLine(mf_out, 0,1,domain,vert_axis);
    level_mean_theta    = sumToLine(mf_out, 1,1,domain,vert_axis);
    horiz_mean_sgs_energy  = sumToLine(mf_out, 2,1,domain,vert_axis);
    horiz_mean_vert_mom_diff   = sumToLine(mf_out, 3,1,domain,vert_axis);
    horiz_mean_vert_heat_diff   = sumToLine(mf_out, 4,1,domain,vert_axis);
    level_mean_u_variance    = sumToLine(mf_out, 5,1,domain,vert_axis);
    level_mean_u_v_cov    = sumToLine(mf_out, 6,1,domain,vert_axis);
    level_mean_v_variance    = sumToLine(mf_out, 7,1,domain,vert_axis);
    level_mean_u_theta_flux   = sumToLine(mf_out, 8,1,domain,vert_axis);
    level_mean_v_theta_flux   = sumToLine(mf_out, 9,1,domain,vert_axis);
    level_mean_theta_variance  = sumToLine(mf_out,10,1,domain,vert_axis);
    h_avg_kinetic_flux_u = sumToLine(mf_out,11,1,domain,vert_axis);
    h_avg_kinetic_flux_v = sumToLine(mf_out,12,1,domain,vert_axis);
    horiz_mean_pressure     = sumToLine(mf_out,13,1,domain,vert_axis);
    horiz_mean_pressure_flux_x    = sumToLine(mf_out,14,1,domain,vert_axis);
    horiz_mean_pressure_flux_y    = sumToLine(mf_out,15,1,domain,vert_axis);
    level_mean_vapor    = sumToLine(mf_out,16,1,domain,vert_axis);
    level_mean_cloud    = sumToLine(mf_out,17,1,domain,vert_axis);
    level_mean_rain    = sumToLine(mf_out,18,1,domain,vert_axis);
    level_mean_ice    = sumToLine(mf_out,19,1,domain,vert_axis);
    level_mean_snow    = sumToLine(mf_out,20,1,domain,vert_axis);
    level_mean_graupel    = sumToLine(mf_out,21,1,domain,vert_axis);
    level_mean_vtheta   = sumToLine(mf_out,22,1,domain,vert_axis);

    level_mean_u_w_cov    = sumToLine(mf_out_staggered,0,1,staggered_domain,vert_axis);
    level_mean_v_w_cov    = sumToLine(mf_out_staggered,1,1,staggered_domain,vert_axis);
    level_mean_w_variance    = sumToLine(mf_out_staggered,2,1,staggered_domain,vert_axis);
    level_mean_w_theta_flux   = sumToLine(mf_out_staggered,3,1,staggered_domain,vert_axis);
    h_avg_kinetic_flux_w = sumToLine(mf_out_staggered,4,1,staggered_domain,vert_axis);
    horiz_mean_pressure_flux_z    = sumToLine(mf_out_staggered,5,1,staggered_domain,vert_axis);
    level_mean_w_vapor_flux   = sumToLine(mf_out_staggered,6,1,staggered_domain,vert_axis);
    level_mean_w_cloud_flux   = sumToLine(mf_out_staggered,7,1,staggered_domain,vert_axis);
    level_mean_w_rain_flux   = sumToLine(mf_out_staggered,8,1,staggered_domain,vert_axis);
    level_mean_w_vtheta_flux  = sumToLine(mf_out_staggered,9,1,staggered_domain,vert_axis);

    Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));
    int unstaggered_size = level_mean_w.size() - 1;
    for (int k = 0; k < unstaggered_size; ++k) {
        level_mean_u[k]     /= slab_area;
        level_mean_v[k]     /= slab_area;
        level_mean_air_density[k]   /= slab_area;
        horiz_mean_sgs_energy[k]  /= slab_area;
        horiz_mean_vert_mom_diff[k]   /= slab_area;
        horiz_mean_vert_heat_diff[k]   /= slab_area;
        level_mean_theta[k]    /= slab_area;
        level_mean_theta_variance[k]  /= slab_area;
        level_mean_u_variance[k]    /= slab_area;
        level_mean_u_v_cov[k]    /= slab_area;
        level_mean_v_variance[k]    /= slab_area;
        level_mean_u_theta_flux[k]   /= slab_area;
        level_mean_v_theta_flux[k]   /= slab_area;
        h_avg_kinetic_flux_u[k] /= slab_area;
        h_avg_kinetic_flux_v[k] /= slab_area;
        horiz_mean_pressure[k]     /= slab_area;
        horiz_mean_pressure_flux_x[k]    /= slab_area;
        horiz_mean_pressure_flux_y[k]    /= slab_area;
        level_mean_vapor[k]    /= slab_area;
        level_mean_cloud[k]    /= slab_area;
        level_mean_rain[k]    /= slab_area;
        level_mean_ice[k]    /= slab_area;
        level_mean_snow[k]    /= slab_area;
        level_mean_graupel[k]    /= slab_area;
        level_mean_vtheta[k]   /= slab_area;
    }

    for (int k = 0; k < unstaggered_size+1; ++k) {
        level_mean_w[k]     /= slab_area;
        level_mean_u_w_cov[k]    /= slab_area;
        level_mean_v_w_cov[k]    /= slab_area;
        level_mean_w_variance[k]    /= slab_area;
        level_mean_w_theta_flux[k]   /= slab_area;
        h_avg_kinetic_flux_w[k] /= slab_area;
        horiz_mean_pressure_flux_z[k]    /= slab_area;
        level_mean_w_vapor_flux[k]   /= slab_area;
        level_mean_w_cloud_flux[k]   /= slab_area;
        level_mean_w_rain_flux[k]   /= slab_area;
        level_mean_w_vtheta_flux[k]  /= slab_area;
    }
}

void
ATMSIM::compute_stress_profiles_stag (Gpu::HostVector<Real>& level_mean_stress11, Gpu::HostVector<Real>& level_mean_stress12,
                                  Gpu::HostVector<Real>& level_mean_stress13, Gpu::HostVector<Real>& level_mean_stress22,
                                  Gpu::HostVector<Real>& level_mean_stress23, Gpu::HostVector<Real>& level_mean_stress33,
                                  Gpu::HostVector<Real>& horiz_mean_vert_heat_flux,  Gpu::HostVector<Real>& horiz_mean_vert_scalar1_flux,
                                  Gpu::HostVector<Real>& horiz_mean_vert_scalar2_flux, Gpu::HostVector<Real>& horiz_mean_dissipation)
{
    int lev = 0;

    MultiFab mf_out(grids[lev], dmap[lev], 10, 0);

    MultiFab mf_out_staggered(convert(grids[lev], IntVect(0,0,1)), dmap[lev], 5, 0);

    MultiFab mf_density(vars_next[lev][Vars::cons], make_alias, 0, 1);

    bool l_humid_on   = ( solveConfig.moist_physics_kind != MoistureScheme::None );

    for ( MFIter mfi(mf_out,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& patch_arr = mf_out.array(mfi);
        const Array4<Real>& fab_arr_staggered = mf_out_staggered.array(mfi);

        const Array4<const Real>& rho_fab_view = mf_density.const_array(mfi);

        const Array4<const Real>& stress11_arr = Tau[lev][StressIndex::stress_xx]->const_array(mfi);
        const Array4<const Real>& stress12_arr = Tau[lev][StressIndex::shear_stress_12]->const_array(mfi);
        const Array4<const Real>& stress13_arr = Tau[lev][StressIndex::stress13_mf]->const_array(mfi);
        const Array4<const Real>& stress22_arr = Tau[lev][StressIndex::stress_yy]->const_array(mfi);
        const Array4<const Real>& stress23_arr = Tau[lev][StressIndex::stress23_mf]->const_array(mfi);
        const Array4<const Real>& stress33_arr = Tau[lev][StressIndex::stress_zz]->const_array(mfi);

        const Array4<const Real>& heatflux3_arr = subfilter_hfx3_lev[lev]->const_array(mfi);
        const Array4<const Real>& q1_zflux_arr = (l_humid_on) ? subfilter_q1fx3_lev[lev]->const_array(mfi) :
                                                              Array4<const Real>{};
        const Array4<const Real>& q2_zflux_arr = (l_humid_on) ? subfilter_q2fx3_lev[lev]->const_array(mfi) :
                                                              Array4<const Real>{};
        const Array4<const Real>& dissipation_arr = subfilter_diss_lev[lev]->const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            patch_arr(i, j, k, 0) = stress11_arr(i,j,k) / rho_fab_view(i,j,k);
            patch_arr(i, j, k, 1) = ( stress12_arr(i,j  ,k) + stress12_arr(i+1,j  ,k)
                                  + stress12_arr(i,j+1,k) + stress12_arr(i+1,j+1,k) )
                                / (   rho_fab_view(i,j  ,k) +   rho_fab_view(i+1,j  ,k)
                                  +   rho_fab_view(i,j+1,k) +   rho_fab_view(i+1,j+1,k) );
            patch_arr(i, j, k, 3) = stress22_arr(i,j,k) / rho_fab_view(i,j,k);
            patch_arr(i, j, k, 5) = stress33_arr(i,j,k) / rho_fab_view(i,j,k);
            patch_arr(i, j, k, 9) =  dissipation_arr(i,j,k) / rho_fab_view(i,j,k);
        });

        const Box& zbx = mfi.tilebox(IntVect(0,0,1));
        ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Real rho_stagger_val = half_value * (rho_fab_view(i,j,k-1) + rho_fab_view(i,j,k));
            fab_arr_staggered(i,j,k,0) = half_value*(stress13_arr(i,j,k) + stress13_arr(i+1,j  ,k)) / rho_stagger_val;
            fab_arr_staggered(i,j,k,1) = half_value*(stress23_arr(i,j,k) + stress23_arr(i  ,j+1,k)) / rho_stagger_val;

            fab_arr_staggered(i,j,k,2) = heatflux3_arr(i,j,k) / rho_stagger_val;
            fab_arr_staggered(i,j,k,3) = (l_humid_on) ? q1_zflux_arr(i,j,k) / rho_stagger_val : zero;
            fab_arr_staggered(i,j,k,4) = (l_humid_on) ? q2_zflux_arr(i,j,k) / rho_stagger_val : zero;
        });
    }

    int vert_axis = 2;
    auto domain = geom[0].Domain();
    Box staggered_domain = domain;
    staggered_domain.convert(IntVect(0,0,1));

    level_mean_stress11 = sumToLine(mf_out,0,1,domain,vert_axis);
    level_mean_stress12 = sumToLine(mf_out,1,1,domain,vert_axis);
    level_mean_stress22 = sumToLine(mf_out,3,1,domain,vert_axis);
    level_mean_stress33 = sumToLine(mf_out,5,1,domain,vert_axis);
    horiz_mean_dissipation  = sumToLine(mf_out,9,1,domain,vert_axis);

    level_mean_stress13 = sumToLine(mf_out_staggered,0,1,staggered_domain,vert_axis);
    level_mean_stress23 = sumToLine(mf_out_staggered,1,1,staggered_domain,vert_axis);
    horiz_mean_vert_heat_flux  = sumToLine(mf_out_staggered,2,1,staggered_domain,vert_axis);
    horiz_mean_vert_scalar1_flux = sumToLine(mf_out_staggered,3,1,staggered_domain,vert_axis);
    horiz_mean_vert_scalar2_flux = sumToLine(mf_out_staggered,4,1,staggered_domain,vert_axis);

    int stress_count =  level_mean_stress11.size();

    Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));
    for (int k = 0; k < stress_count; ++k) {
        level_mean_stress11[k] /= slab_area;
        level_mean_stress12[k] /= slab_area;
        level_mean_stress13[k] /= slab_area;
        level_mean_stress22[k] /= slab_area;
        level_mean_stress23[k] /= slab_area;
        level_mean_stress33[k] /= slab_area;
        horiz_mean_vert_heat_flux[k] /= slab_area;
        horiz_mean_vert_scalar1_flux[k] /= slab_area;
        horiz_mean_vert_scalar2_flux[k] /= slab_area;
        horiz_mean_dissipation[k] /= slab_area;
    }
    level_mean_stress13[stress_count] /= slab_area;
    level_mean_stress23[stress_count] /= slab_area;
    horiz_mean_vert_heat_flux[stress_count]  /= slab_area;
    horiz_mean_vert_scalar1_flux[stress_count] /= slab_area;
    horiz_mean_vert_scalar2_flux[stress_count] /= slab_area;
}

void
ATMSIM::compute_tendency_profiles_stag (Gpu::HostVector<Real>& level_mean_temperature_tendency,  Gpu::HostVector<Real>& level_mean_moisture_tendency,
                                  Gpu::HostVector<Real>& level_mean_subsidence,   Gpu::HostVector<Real>& level_mean_theta_tendency,
                                  Gpu::HostVector<Real>& level_mean_moist_heat_tendency, Gpu::HostVector<Real>& level_mean_vtheta_tendency,
                                  Gpu::HostVector<Real>& level_mean_vapor_tendency, Gpu::HostVector<Real>& level_mean_cloud_vtendency,
                                  Gpu::HostVector<Real>& level_mean_temp_nudge, Gpu::HostVector<Real>& level_mean_moisture_nudge,
                                  Gpu::HostVector<Real>& level_mean_u_nudge, Gpu::HostVector<Real>& level_mean_v_nudge)
{
    int lev = 0;
    int vert_axis = 2;
    auto domain = geom[0].Domain();
    int nz = domain.length(2);

    if (solveConfig.synoptic_forcing) {
        level_mean_temperature_tendency   = sumToLine(*lsforce_data[lev], 0,1,domain,vert_axis);
        level_mean_moisture_tendency   = sumToLine(*lsforce_data[lev], 1,1,domain,vert_axis);
        level_mean_subsidence    = sumToLine(*lsforce_data[lev], 2,1,domain,vert_axis);

        level_mean_theta_tendency   = sumToLine(*lsforce_data[lev], 3,1,domain,vert_axis);
        level_mean_moist_heat_tendency   = sumToLine(*lsforce_data[lev], 4,1,domain,vert_axis);
        level_mean_vtheta_tendency   = sumToLine(*lsforce_data[lev], 5,1,domain,vert_axis);
        level_mean_vapor_tendency   = sumToLine(*lsforce_data[lev], 6,1,domain,vert_axis);
        level_mean_cloud_vtendency  = sumToLine(*lsforce_data[lev], 7,1,domain,vert_axis);
    } else {
        level_mean_temperature_tendency = Gpu::HostVector<Real>(nz, zero);
        level_mean_moisture_tendency = Gpu::HostVector<Real>(nz, zero);
        level_mean_subsidence  = Gpu::HostVector<Real>(nz, zero);
        level_mean_theta_tendency = Gpu::HostVector<Real>(nz, zero);
        level_mean_moist_heat_tendency = Gpu::HostVector<Real>(nz, zero);
        level_mean_vtheta_tendency = Gpu::HostVector<Real>(nz, zero);
        level_mean_vapor_tendency = Gpu::HostVector<Real>(nz, zero);
        level_mean_cloud_vtendency = Gpu::HostVector<Real>(nz, zero);
    }

    if (solveConfig.relax_from_input_sounding) {
        level_mean_temp_nudge   = sumToLine(*nudging_ref_fields[lev], 0,1,domain,vert_axis);
        level_mean_moisture_nudge   = sumToLine(*nudging_ref_fields[lev], 1,1,domain,vert_axis);
        level_mean_u_nudge   = sumToLine(*nudging_ref_fields[lev], 2,1,domain,vert_axis);
        level_mean_v_nudge   = sumToLine(*nudging_ref_fields[lev], 3,1,domain,vert_axis);
    } else {
        level_mean_temp_nudge = Gpu::HostVector<Real>(nz, zero);
        level_mean_moisture_nudge = Gpu::HostVector<Real>(nz, zero);
        level_mean_u_nudge = Gpu::HostVector<Real>(nz, zero);
        level_mean_v_nudge = Gpu::HostVector<Real>(nz, zero);
    }

    Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));
    for (int k = 0; k < nz; ++k) {
        if (solveConfig.synoptic_forcing) {
            level_mean_temperature_tendency[k]     /= slab_area;
            level_mean_moisture_tendency[k]     /= slab_area;
            level_mean_subsidence[k]      /= slab_area;

            level_mean_theta_tendency[k]     /= slab_area;
            level_mean_moist_heat_tendency[k]     /= slab_area;
            level_mean_vtheta_tendency[k]     /= slab_area;
            level_mean_vapor_tendency[k]     /= slab_area;
            level_mean_cloud_vtendency[k]    /= slab_area;
        }

        if (solveConfig.relax_from_input_sounding) {
            level_mean_temp_nudge[k]    /= slab_area;
            level_mean_moisture_nudge[k]    /= slab_area;
            level_mean_u_nudge[k]    /= slab_area;
            level_mean_v_nudge[k]    /= slab_area;
        }
    }
}
