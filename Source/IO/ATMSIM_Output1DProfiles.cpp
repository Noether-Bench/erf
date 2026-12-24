#include <iomanip>
#include <limits>
#include "AtmSim_Constants.H"

#include "ATMSIM.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_MoistUtils.H"
#include <filesystem>
namespace fs = std::filesystem;

using namespace amrex;

void
ATMSIM::dump_1D_profiles (double time)
{
    BL_PROFILE("ATMSIM::dump_1D_profiles()");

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
        if (NumDataLogs() > 1) {
            compute_diag_profiles(time,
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
            compute_stress_profiles(level_mean_stress11, level_mean_stress12, level_mean_stress13,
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

        int u_level_count =  level_mean_u.size();

        auto const& dx = geom[0].CellSizeArray();
        if (ParallelDescriptor::IOProcessor()) {
            if (NumDataLogs() > 1) {
                std::ostream& profile_log1 = DataLog(1);
                if (profile_log1.good()) {
                  for (int k = 0; k < u_level_count; k++) {
                      Real z;
                      if (level_heights_stag[0].size() > 1) {
                          z = half_value * (level_heights_stag[0][k] + level_heights_stag[0][k+1]);
                      } else {
                          z = geom[0].ProbLo(2) + (k + half_value)* dx[2];
                      }
                      profile_log1 << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time << " "
                                << std::setw(data_field_width) << std::setprecision(data_field_precision) << z << " "
                                << level_mean_u[k]   << " " << level_mean_v[k]   << " " << level_mean_w[k]     << " "
                                << level_mean_air_density[k] << " " << level_mean_theta[k]  << " " << horiz_mean_sgs_energy[k] << " "
                                << horiz_mean_vert_mom_diff[k] << " " << horiz_mean_vert_heat_diff[k] << " "
                                << level_mean_vapor[k]  << " " << level_mean_cloud[k]  << " " << level_mean_rain[k]    << " "
                                << level_mean_ice[k]  << " " << level_mean_snow[k]  << " " << level_mean_graupel[k]
                                << std::endl;
                  }
                }
            }

            if (NumDataLogs() > 2) {
                std::ostream& profile_log2 = DataLog(2);
                if (profile_log2.good()) {
                  for (int k = 0; k < u_level_count; k++) {
                      Real z;
                      if (level_heights_stag[0].size() > 1) {
                          z = half_value * (level_heights_stag[0][k] + level_heights_stag[0][k+1]);
                      } else {
                          z = geom[0].ProbLo(2) + (k + half_value)* dx[2];
                      }
                      Real thv = level_mean_vtheta[k];
                      profile_log2 << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time << " "
                                << std::setw(data_field_width) << std::setprecision(data_field_precision) << z << " "
                                << level_mean_u_variance[k]   - level_mean_u[k]*level_mean_u[k]  << " "
                                << level_mean_u_v_cov[k]   - level_mean_u[k]*level_mean_v[k]  << " "
                                << level_mean_u_w_cov[k]   - level_mean_u[k]*level_mean_w[k]  << " "
                                << level_mean_v_variance[k]   - level_mean_v[k]*level_mean_v[k]  << " "
                                << level_mean_v_w_cov[k]   - level_mean_v[k]*level_mean_w[k]  << " "
                                << level_mean_w_variance[k]   - level_mean_w[k]*level_mean_w[k]  << " "
                                << level_mean_u_theta_flux[k]  - level_mean_u[k]*level_mean_theta[k] << " "
                                << level_mean_v_theta_flux[k]  - level_mean_v[k]*level_mean_theta[k] << " "
                                << level_mean_w_theta_flux[k]  - level_mean_w[k]*level_mean_theta[k] << " "
                                << level_mean_theta_variance[k] - level_mean_theta[k]*level_mean_theta[k] << " "
                                << h_avg_kinetic_flux_u[k]
                                 - (level_mean_u_variance[k] + level_mean_v_variance[k] + level_mean_w_variance[k])*level_mean_u[k]
                                 - 2*(level_mean_u[k]*level_mean_u_variance[k] + level_mean_v[k]*level_mean_u_v_cov[k] + level_mean_w[k]*level_mean_u_w_cov[k])
                                 + 2*(level_mean_u[k]*level_mean_u[k] + level_mean_v[k]*level_mean_v[k] + level_mean_w[k]*level_mean_w[k])*level_mean_u[k]
                                   << " "
                                << h_avg_kinetic_flux_v[k]
                                 - (level_mean_u_variance[k] + level_mean_v_variance[k] + level_mean_w_variance[k])*level_mean_v[k]
                                 - 2*(level_mean_u[k]*level_mean_u_v_cov[k] + level_mean_v[k]*level_mean_v_variance[k] + level_mean_w[k]*level_mean_v_w_cov[k])
                                 + 2*(level_mean_u[k]*level_mean_u[k] + level_mean_v[k]*level_mean_v[k] + level_mean_w[k]*level_mean_w[k])*level_mean_v[k]
                                   << " "
                                << h_avg_kinetic_flux_w[k]
                                 - (level_mean_u_variance[k] + level_mean_v_variance[k] + level_mean_w_variance[k])*level_mean_w[k]
                                 - 2*(level_mean_u[k]*level_mean_u_w_cov[k] + level_mean_v[k]*level_mean_v_w_cov[k] + level_mean_w[k]*level_mean_w_variance[k])
                                 + 2*(level_mean_u[k]*level_mean_u[k] + level_mean_v[k]*level_mean_v[k] + level_mean_w[k]*level_mean_w[k])*level_mean_w[k]
                                   << " "
                                << horiz_mean_pressure_flux_x[k]   - horiz_mean_pressure[k]*level_mean_u[k] << " "
                                << horiz_mean_pressure_flux_y[k]   - horiz_mean_pressure[k]*level_mean_v[k] << " "
                                << horiz_mean_pressure_flux_z[k]   - horiz_mean_pressure[k]*level_mean_w[k] << " "
                                << level_mean_w_vapor_flux[k]  - level_mean_vapor[k]*level_mean_w[k] << " "
                                << level_mean_w_cloud_flux[k]  - level_mean_cloud[k]*level_mean_w[k] << " "
                                << level_mean_w_rain_flux[k]  - level_mean_rain[k]*level_mean_w[k] << " "
                                << level_mean_w_vtheta_flux[k] - level_mean_w[k]*thv
                                << std::endl;
                  }
                }
            }

            if (NumDataLogs() > 3 && time > zero && stress_present) {
                std::ostream& profile_log3 = DataLog(3);
                if (profile_log3.good()) {
                  for (int k = 0; k < u_level_count; k++) {
                      Real z;
                      if (level_heights_stag[0].size() > 1) {
                          z = half_value * (level_heights_stag[0][k] + level_heights_stag[0][k+1]);
                      } else {
                          z = geom[0].ProbLo(2) + (k + half_value)* dx[2];
                      }
                      profile_log3 << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time << " "
                                << std::setw(data_field_width) << std::setprecision(data_field_precision) << z << " "
                                << level_mean_stress11[k]  << " " << level_mean_stress12[k] << " " << level_mean_stress13[k] << " "
                                << level_mean_stress22[k]  << " " << level_mean_stress23[k] << " " << level_mean_stress33[k] << " "
                                << h_avg_subgrid_heat_flux[k] << " "
                                << h_avg_subgrid_q1_flux[k] << " " << h_avg_subgrid_q2_flux[k] << " "
                                << h_avg_subgrid_dissipation[k]
                                << std::endl;
                  }
                }
            }

            if (NumDataLogs() > 4 && time > 0.) {
                std::ostream& profile_log4 = DataLog(4);
                if (profile_log4.good()) {
                    for (int k = 0; k < u_level_count; k++) {
                        Real z;
                        if (level_heights_stag[0].size() > 1) {
                            z = half_value * (level_heights_stag[0][k] + level_heights_stag[0][k+1]);
                        } else {
                            z = geom[0].ProbLo(2) + (k + half_value)* dx[2];
                        }
                        profile_log4 << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time << " "
                                  << std::setw(data_field_width) << std::setprecision(data_field_precision) << z << " "
                                  << level_mean_temperature_tendency[k]  << " " << level_mean_moisture_tendency[k]   << " " << level_mean_subsidence[k]   << " "
                                  << level_mean_theta_tendency[k] << " " << level_mean_moist_heat_tendency[k]  << " " << level_mean_vtheta_tendency[k] << " "
                                  << level_mean_vapor_tendency[k] << " " << level_mean_cloud_vtendency[k] << " " << level_mean_temp_nudge[k] << " "
                                  << level_mean_moisture_nudge[k] << " " << level_mean_u_nudge[k]  << " " << level_mean_v_nudge[k]
                                  << std::endl;
                  }
                }
            }
        }
    }
}

void
ATMSIM::compute_diag_profiles (double  ,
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
    MultiFab mf_out(grids[lev], dmap[lev], 33, 0);

    MultiFab mf_velocity(grids[lev], dmap[lev], AMREX_SPACEDIM, 0);

    MultiFab  x_vel_cc(mf_velocity, make_alias, 0, 1);
    MultiFab  y_vel_cc(mf_velocity, make_alias, 1, 1);
    MultiFab  z_vel_cc(mf_velocity, make_alias, 2, 1);

    average_face_to_cellcenter(mf_velocity,0,
        Array<const MultiFab*,3>{&vars_next[lev][Vars::xvel],&vars_next[lev][Vars::yvel],&vars_next[lev][Vars::zvel]});

    int vert_axis = 2;
    auto domain = geom[0].Domain();

    level_mean_u  = sumToLine(mf_velocity ,0,1,domain,vert_axis);
    level_mean_v  = sumToLine(mf_velocity ,1,1,domain,vert_axis);
    level_mean_w  = sumToLine(mf_velocity ,2,1,domain,vert_axis);

    int u_level_count =  level_mean_u.size();

    Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));
    for (int k = 0; k < u_level_count; ++k) {
        level_mean_u[k] /= slab_area; level_mean_v[k] /= slab_area; level_mean_w[k] /= slab_area;
    }

    Gpu::DeviceVector<Real> device_u_mean(u_level_count, zero);
    Gpu::DeviceVector<Real> device_v_mean(u_level_count, zero);
    Gpu::DeviceVector<Real> device_w_mean(u_level_count, zero);


    Gpu::copy(Gpu::hostToDevice, level_mean_u.begin(), level_mean_u.end(), device_u_mean.begin());
    Gpu::copy(Gpu::hostToDevice, level_mean_v.begin(), level_mean_v.end(), device_v_mean.begin());
    Gpu::copy(Gpu::hostToDevice, level_mean_w.begin(), level_mean_w.end(), device_w_mean.begin());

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
        const Array4<Real>& u_cell_arr =  x_vel_cc.array(mfi);
        const Array4<Real>& v_cell_arr =  y_vel_cc.array(mfi);
        const Array4<Real>& w_cc_view =  z_vel_cc.array(mfi);
        const Array4<Real>& cell_state_arr = mf_conserved.array(mfi);
        const Array4<Real>&   ref_pressure_arr = hydrostatic_pressure.array(mfi);
        const Array4<const Real>& eddy_diff_arr = (eta_field_ptr) ? eta_field_ptr->const_array(mfi) :
                                                        Array4<const Real>{};

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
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
            patch_arr(i, j, k, 7) = u_cell_arr(i,j,k) * w_cc_view(i,j,k);
            patch_arr(i, j, k, 8) = v_cell_arr(i,j,k) * v_cell_arr(i,j,k);
            patch_arr(i, j, k, 9) = v_cell_arr(i,j,k) * w_cc_view(i,j,k);
            patch_arr(i, j, k,10) = w_cc_view(i,j,k) * w_cc_view(i,j,k);
            patch_arr(i, j, k,11) = u_cell_arr(i,j,k) * pottemp;
            patch_arr(i, j, k,12) = v_cell_arr(i,j,k) * pottemp;
            patch_arr(i, j, k,13) = w_cc_view(i,j,k) * pottemp;
            patch_arr(i, j, k,14) = pottemp * pottemp;
            patch_arr(i, j, k,32) = pottemp;

            Real vel_sq_sum = patch_arr(i,j,k,5) + patch_arr(i,j,k,8) + patch_arr(i,j,k,10);
            patch_arr(i, j, k,15) = vel_sq_sum * u_cell_arr(i,j,k);
            patch_arr(i, j, k,16) = vel_sq_sum * v_cell_arr(i,j,k);
            patch_arr(i, j, k,17) = vel_sq_sum * w_cc_view(i,j,k);

            if (!moisture_active) {
                Real p = getPressureFromRhoTheta(cell_state_arr(i, j, k, RhoPotTemp_comp));
                p -= ref_pressure_arr(i,j,k);
                patch_arr(i, j, k,18) = p;
                patch_arr(i, j, k,19) = p * u_cell_arr(i,j,k);
                patch_arr(i, j, k,20) = p * v_cell_arr(i,j,k);
                patch_arr(i, j, k,21) = p * w_cc_view(i,j,k);
                patch_arr(i, j, k,22) = zero;
                patch_arr(i, j, k,23) = zero;
                patch_arr(i, j, k,24) = zero;
                patch_arr(i, j, k,25) = zero;
                patch_arr(i, j, k,26) = zero;
                patch_arr(i, j, k,27) = zero;
                patch_arr(i, j, k,28) = zero;
                patch_arr(i, j, k,29) = zero;
                patch_arr(i, j, k,30) = zero;
                patch_arr(i, j, k,31) = w_cc_view(i,j,k) * pottemp;
            }
        });
    }

    if (moisture_active)
    {
        for ( MFIter mfi(mf_conserved,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& patch_arr  = mf_out.array(mfi);
            const Array4<Real>& cell_state_arr = mf_conserved.array(mfi);
            const Array4<Real>& u_cell_arr =  x_vel_cc.array(mfi);
            const Array4<Real>& v_cell_arr =  y_vel_cc.array(mfi);
            const Array4<Real>& w_cc_view =  z_vel_cc.array(mfi);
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
                Real p  = getPressureFromRhoTheta(cell_state_arr(i, j, k, RhoPotTemp_comp), qv);

                p -= ref_pressure_arr(i,j,k);
                patch_arr(i, j, k,18) = p;
                patch_arr(i, j, k,19) = p * u_cell_arr(i,j,k);
                patch_arr(i, j, k,20) = p * v_cell_arr(i,j,k);
                patch_arr(i, j, k,21) = p * w_cc_view(i,j,k);
                patch_arr(i, j, k,22) = qv;
                patch_arr(i, j, k,23) = qc;
                patch_arr(i, j, k,24) = qr;
                patch_arr(i, j, k,25) = w_cc_view(i,j,k) * qv;
                patch_arr(i, j, k,26) = w_cc_view(i,j,k) * qc;
                patch_arr(i, j, k,27) = w_cc_view(i,j,k) * qr;
                patch_arr(i, j, k,28) = (cons_ice_comp > -1) ?
                    cell_state_arr(i,j,k,cons_ice_comp) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                patch_arr(i, j, k,29) = (cons_snow_comp > -1) ?
                    cell_state_arr(i,j,k,cons_snow_comp) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                patch_arr(i, j, k,30) = (cons_graupel_comp > -1) ?
                    cell_state_arr(i,j,k,cons_graupel_comp) / cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                Real thv = CellVirtualTheta(i, j, k, cell_state_arr, humid_indices);
                patch_arr(i, j, k,31) = w_cc_view(i,j,k) * thv;
                patch_arr(i, j, k,32) = thv;
            });
        }
    }

    level_mean_air_density   = sumToLine(mf_out, 0,1,domain,vert_axis);
    level_mean_theta    = sumToLine(mf_out, 1,1,domain,vert_axis);
    horiz_mean_sgs_energy  = sumToLine(mf_out, 2,1,domain,vert_axis);
    horiz_mean_vert_mom_diff   = sumToLine(mf_out, 3,1,domain,vert_axis);
    horiz_mean_vert_heat_diff   = sumToLine(mf_out, 4,1,domain,vert_axis);
    level_mean_u_variance    = sumToLine(mf_out, 5,1,domain,vert_axis);
    level_mean_u_v_cov    = sumToLine(mf_out, 6,1,domain,vert_axis);
    level_mean_u_w_cov    = sumToLine(mf_out, 7,1,domain,vert_axis);
    level_mean_v_variance    = sumToLine(mf_out, 8,1,domain,vert_axis);
    level_mean_v_w_cov    = sumToLine(mf_out, 9,1,domain,vert_axis);
    level_mean_w_variance    = sumToLine(mf_out,10,1,domain,vert_axis);
    level_mean_u_theta_flux   = sumToLine(mf_out,11,1,domain,vert_axis);
    level_mean_v_theta_flux   = sumToLine(mf_out,12,1,domain,vert_axis);
    level_mean_w_theta_flux   = sumToLine(mf_out,13,1,domain,vert_axis);
    level_mean_theta_variance  = sumToLine(mf_out,14,1,domain,vert_axis);
    h_avg_kinetic_flux_u = sumToLine(mf_out,15,1,domain,vert_axis);
    h_avg_kinetic_flux_v = sumToLine(mf_out,16,1,domain,vert_axis);
    h_avg_kinetic_flux_w = sumToLine(mf_out,17,1,domain,vert_axis);
    horiz_mean_pressure     = sumToLine(mf_out,18,1,domain,vert_axis);
    horiz_mean_pressure_flux_x    = sumToLine(mf_out,19,1,domain,vert_axis);
    horiz_mean_pressure_flux_y    = sumToLine(mf_out,20,1,domain,vert_axis);
    horiz_mean_pressure_flux_z    = sumToLine(mf_out,21,1,domain,vert_axis);
    level_mean_vapor    = sumToLine(mf_out,22,1,domain,vert_axis);
    level_mean_cloud    = sumToLine(mf_out,23,1,domain,vert_axis);
    level_mean_rain    = sumToLine(mf_out,24,1,domain,vert_axis);
    level_mean_w_vapor_flux   = sumToLine(mf_out,25,1,domain,vert_axis);
    level_mean_w_cloud_flux   = sumToLine(mf_out,26,1,domain,vert_axis);
    level_mean_w_rain_flux   = sumToLine(mf_out,27,1,domain,vert_axis);
    level_mean_ice    = sumToLine(mf_out,28,1,domain,vert_axis);
    level_mean_snow    = sumToLine(mf_out,29,1,domain,vert_axis);
    level_mean_graupel    = sumToLine(mf_out,30,1,domain,vert_axis);
    level_mean_w_vtheta_flux  = sumToLine(mf_out,31,1,domain,vert_axis);
    level_mean_vtheta   = sumToLine(mf_out,32,1,domain,vert_axis);

    int h_avg_u_count = static_cast<int>(level_mean_u.size());
    for (int k = 0; k < h_avg_u_count; ++k) {
        level_mean_air_density[k] /= slab_area;
        horiz_mean_sgs_energy[k]  /= slab_area;
        horiz_mean_vert_mom_diff[k]   /= slab_area;
        horiz_mean_vert_heat_diff[k]   /= slab_area;
        level_mean_theta[k]    /= slab_area;
        level_mean_theta_variance[k]  /= slab_area;
        level_mean_u_variance[k]    /= slab_area;
        level_mean_u_v_cov[k]    /= slab_area;
        level_mean_u_w_cov[k]    /= slab_area;
        level_mean_v_variance[k]    /= slab_area;
        level_mean_v_w_cov[k]    /= slab_area;
        level_mean_w_variance[k]    /= slab_area;
        level_mean_u_theta_flux[k]   /= slab_area;
        level_mean_v_theta_flux[k]   /= slab_area;
        level_mean_w_theta_flux[k]   /= slab_area;
        h_avg_kinetic_flux_u[k] /= slab_area;
        h_avg_kinetic_flux_v[k] /= slab_area;
        h_avg_kinetic_flux_w[k] /= slab_area;
        horiz_mean_pressure[k]     /= slab_area;
        horiz_mean_pressure_flux_x[k]    /= slab_area;
        horiz_mean_pressure_flux_y[k]    /= slab_area;
        horiz_mean_pressure_flux_z[k]    /= slab_area;
        level_mean_vapor[k]    /= slab_area;
        level_mean_cloud[k]    /= slab_area;
        level_mean_rain[k]    /= slab_area;
        level_mean_w_vapor_flux[k]   /= slab_area;
        level_mean_w_cloud_flux[k]   /= slab_area;
        level_mean_w_rain_flux[k]   /= slab_area;
        level_mean_ice[k]    /= slab_area;
        level_mean_snow[k]    /= slab_area;
        level_mean_graupel[k]    /= slab_area;
        level_mean_w_vtheta_flux[k]  /= slab_area;
        level_mean_vtheta[k]   /= slab_area;
    }

}

void
ATMSIM::compute_stress_profiles (Gpu::HostVector<Real>& level_mean_stress11, Gpu::HostVector<Real>& level_mean_stress12,
                             Gpu::HostVector<Real>& level_mean_stress13, Gpu::HostVector<Real>& level_mean_stress22,
                             Gpu::HostVector<Real>& level_mean_stress23, Gpu::HostVector<Real>& level_mean_stress33,
                             Gpu::HostVector<Real>& horiz_mean_vert_heat_flux,  Gpu::HostVector<Real>& horiz_mean_vert_scalar1_flux,
                             Gpu::HostVector<Real>& horiz_mean_vert_scalar2_flux, Gpu::HostVector<Real>& horiz_mean_dissipation)
{
    int lev = 0;

    MultiFab mf_out(grids[lev], dmap[lev], 10, 0);

    MultiFab mf_density(vars_next[lev][Vars::cons], make_alias, 0, 1);

    bool l_humid_on   = ( solveConfig.moist_physics_kind != MoistureScheme::None );

    for ( MFIter mfi(mf_out,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<Real>& patch_arr = mf_out.array(mfi);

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
            patch_arr(i, j, k, 2) = ( stress13_arr(i,j,k  ) + stress13_arr(i+1,j,k  )
                                  + stress13_arr(i,j,k+1) + stress13_arr(i+1,j,k+1) )
                                / (   rho_fab_view(i,j,k  ) +   rho_fab_view(i+1,j,k  )
                                  +   rho_fab_view(i,j,k+1) +   rho_fab_view(i+1,j,k+1) );
            patch_arr(i, j, k, 3) = stress22_arr(i,j,k) / rho_fab_view(i,j,k);
            patch_arr(i, j, k, 4) = ( stress23_arr(i,j,k  ) + stress23_arr(i,j+1,k  )
                                  + stress23_arr(i,j,k+1) + stress23_arr(i,j+1,k+1) )
                                / (   rho_fab_view(i,j,k  ) +   rho_fab_view(i,j+1,k  )
                                  +   rho_fab_view(i,j,k+1) +   rho_fab_view(i,j+1,k+1) );
            patch_arr(i, j, k, 5) = stress33_arr(i,j,k) / rho_fab_view(i,j,k);
            patch_arr(i, j, k, 6) = half_value * ( heatflux3_arr(i,j,k) + heatflux3_arr(i,j,k+1) ) / rho_fab_view(i,j,k);
            patch_arr(i, j, k, 7) = (l_humid_on) ? half_value * ( q1_zflux_arr(i,j,k) + q1_zflux_arr(i,j,k+1) ) / rho_fab_view(i,j,k) : zero;
            patch_arr(i, j, k, 8) = (l_humid_on) ? half_value * ( q2_zflux_arr(i,j,k) + q2_zflux_arr(i,j,k+1) ) / rho_fab_view(i,j,k) : zero;
            patch_arr(i, j, k, 9) =  dissipation_arr(i,j,k) / rho_fab_view(i,j,k);
        });
    }

    int vert_axis = 2;
    auto domain = geom[0].Domain();

    level_mean_stress11 = sumToLine(mf_out,0,1,domain,vert_axis);
    level_mean_stress12 = sumToLine(mf_out,1,1,domain,vert_axis);
    level_mean_stress13 = sumToLine(mf_out,2,1,domain,vert_axis);
    level_mean_stress22 = sumToLine(mf_out,3,1,domain,vert_axis);
    level_mean_stress23 = sumToLine(mf_out,4,1,domain,vert_axis);
    level_mean_stress33 = sumToLine(mf_out,5,1,domain,vert_axis);
    horiz_mean_vert_heat_flux  = sumToLine(mf_out,6,1,domain,vert_axis);
    horiz_mean_vert_scalar1_flux = sumToLine(mf_out,7,1,domain,vert_axis);
    horiz_mean_vert_scalar2_flux = sumToLine(mf_out,8,1,domain,vert_axis);
    horiz_mean_dissipation  = sumToLine(mf_out,9,1,domain,vert_axis);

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
}

void
ATMSIM::SaveLinePlot (const std::string& filename,
                    Vector<std::array<Real, 2>>& xy_points)
{
    std::ofstream ofs(filename);
    if (!ofs.is_open()) {
        amrex::Print() << "Error: Could not open file " << filename << " for writing.\n";
        return;
    }

    ofs << std::setprecision(std::numeric_limits<Real>::max_digits10 - 1) << std::scientific;
    ofs << "# x y\n";

    for (const auto& p : xy_points) {
        ofs << p[0] << " " << p[1] << "\n";
    }

    ofs.close();

    amrex::Print() << "Line plot data written to " << filename << "\n";
}
