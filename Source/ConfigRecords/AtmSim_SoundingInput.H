#ifndef ATMSIM_INPUT_PROFILE_DATA_H_
#define ATMSIM_INPUT_PROFILE_DATA_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>
#include <AMReX_Geometry.H>

#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_Constants.H>
#include <AtmSim_Interpolation_1D.H>
#include <AtmSim_HSEUtils.H>

struct InputProfileData {
public:
    InputProfileData ()
    {
        amrex::ParmParse pp("sim");
        pp.queryAdd("nudging_timescale", nudging_timescale);

        pp.queryAdd("input_sounding_wind_above_ground", wind_relative_to_terrain);

        pp.queryAdd("input_sounding_theta_above_ground", theta_relative_to_terrain);

        n_profile_files = pp.countval("input_profile_file");
        if (n_profile_files > 0) {
            input_profile_file.resize(n_profile_files);
            pp.queryarr("input_profile_file", input_profile_file, 0, n_profile_files);
        } else {
            n_profile_files = 1;
            input_profile_file.resize(n_profile_files);
            input_profile_file[0] = "sounding_file";
        }

        n_profile_times = pp.countval("input_profile_time");

        if (n_profile_times > 0) {
            input_profile_time.resize(n_profile_times);
            pp.queryarr("input_profile_time", input_profile_time, 0, n_profile_times);
        } else {
            n_profile_times = 1;
            input_profile_time.resize(n_profile_times);
            input_profile_time[0] = zero;
        }

    }

    void allocate_profile_arrays ()
    {
        if (n_profile_times != n_profile_files) {
            amrex::Abort("sim.input_profile_file names " + std::to_string(n_profile_files) +
                         " file(s) but sim.input_profile_time gives " + std::to_string(n_profile_times) +
                         " time(s); give one time for each file");
        }
        for (int n = 1; n < n_profile_times; ++n) {
            if (input_profile_time[n] <= input_profile_time[n-1]) {
                amrex::Abort("sim.input_profile_time must be strictly increasing, but time " +
                             std::to_string(n) + " (" + std::to_string(input_profile_time[n]) +
                             ") is not later than time " + std::to_string(n-1) + " (" +
                             std::to_string(input_profile_time[n-1]) + ")");
            }
        }

        ntimes = n_profile_files;

        z_inp_profile.resize(ntimes);
        sounding_potential_temp.resize(ntimes);
        sounding_vapor_mix.resize(ntimes);
        sounding_vel_x.resize(ntimes);
        sounding_vel_y.resize(ntimes);

        z_inp_profile_d.resize(ntimes);
        theta_inp_profile_d.resize(ntimes);
        qv_inp_profile_d.resize(ntimes);
        U_inp_profile_d.resize(ntimes);
        V_inp_profile_d.resize(ntimes);
    }

    void load_from_file (const amrex::Geometry &geom,
                         const amrex::Vector<amrex::Real>& level_heights_stag,
                         int time_slot, bool moist_enabled)
    {
        const int klo = 0;
        const int khi = geom.Domain().bigEnd()[AMREX_SPACEDIM-1];
        const int Nz = geom.Domain().size()[AMREX_SPACEDIM-1];

        const amrex::Real z_bottom = level_heights_stag[klo];
        const amrex::Real ztop_val = level_heights_stag[khi+1];

        z_inp_profile[time_slot].resize(Nz+2);
        sounding_potential_temp[time_slot].resize(Nz+2);
        sounding_vapor_mix[time_slot].resize(Nz+2);
        sounding_vel_x[time_slot].resize(Nz+2);
        sounding_vel_y[time_slot].resize(Nz+2);

        amrex::Print() << "sounding_file file location : " << input_profile_file[time_slot] << std::endl;
        std::ifstream input_profile_reader(input_profile_file[time_slot]);
        if(!input_profile_reader.is_open()) {
            amrex::Error("Error opening the sounding_file file\n");
        }
        else {
            amrex::Print() << "Successfully opened the sounding_file file. Now reading... " << std::endl;
            std::string line;

            amrex::Vector<amrex::Real> z_inp_profile_tmp, theta_inp_profile_tmp, qv_inp_profile_tmp,
                                       U_inp_profile_tmp, V_inp_profile_tmp;

            std::getline(input_profile_reader, line);
            std::istringstream iss(line);
            amrex::Real file_surface_pressure, file_surface_theta, file_surface_qv;
            iss >> file_surface_pressure >> file_surface_theta >> file_surface_qv;
            file_surface_pressure *= 100;
            file_surface_qv *= amrex::Real(0.001);

            if (time_slot == 0) {
                ref_surface_pressure = file_surface_pressure;
                theta_ref_sounding = file_surface_theta;
                qv_ref_sounding    = file_surface_qv;
                has_reference_surface  = true;
            } else {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_reference_surface,
                    "InputProfileData::load_from_file: the first snd_profile must be read before the others");
                if (std::abs(file_surface_pressure - ref_surface_pressure) > surface_pressure_tolerance * ref_surface_pressure) {
                    amrex::Abort("The surface pressure of input snd_profile " + input_profile_file[time_slot] +
                                 " (" + std::to_string(file_surface_pressure * amrex::Real(0.01)) + " hPa) differs from that of " +
                                 input_profile_file[0] + " (" + std::to_string(ref_surface_pressure * amrex::Real(0.01)) +
                                 " hPa); the base state is set once from the first snd_profile, so every "
                                 "input snd_profile must have the same surface pressure");
                }
            }

            z_inp_profile_tmp.push_back(z_bottom);
            theta_inp_profile_tmp.push_back(file_surface_theta);
            qv_inp_profile_tmp.push_back(file_surface_qv);
            U_inp_profile_tmp.push_back(0);
            V_inp_profile_tmp.push_back(0);

            amrex::ParmParse pp_atmsim("sim");

            amrex::Real surf_theta_value = amrex::Real(-1.0);
            amrex::Real legacy_surf_temp = amrex::Real(-1.0);
            pp_atmsim.query("most.pot_surf_temp", surf_theta_value);
            pp_atmsim.query("most.surf_theta_value", legacy_surf_temp);
            if (legacy_surf_temp > amrex::Real(0.0)) { surf_theta_value = legacy_surf_temp; }
            bool surface_temp_given = (surf_theta_value > amrex::Real(0.0));
            if ( time_slot == 0 && surface_temp_given &&
                 !surface_values_agree(surf_theta_value, theta_inp_profile_tmp[0]) ) {
                amrex::Print() << "Input snd_profile temp does not match most.pot_surf_temp" << std::endl;
                amrex::Print() << "Modify one or both to match." << std::endl;
                amrex::Abort();
            }

            amrex::Real surf_q_value = amrex::Real(-1.0);
            pp_atmsim.queryAdd("most.surf_q_value", surf_q_value);
            bool surface_moist_given = (surf_q_value >= amrex::Real(0.0));
            if ( time_slot == 0 && surface_moist_given &&
                 !surface_values_agree(surf_q_value, qv_inp_profile_tmp[0]) ) {
                amrex::Print() << "Input snd_profile qv does not match most.surf_q_value" << std::endl;
                amrex::Print() << "Modify one or both to match." << std::endl;
                amrex::Abort();
            }

            amrex::Real z, pottemp, qv, U, V;

            while(std::getline(input_profile_reader, line)) {
                std::istringstream z_line_stream(line);
                z_line_stream >> z >> pottemp >> qv >> U >> V;

                AMREX_ALWAYS_ASSERT(qv == zero || moist_enabled);

                if (z == z_bottom) {
                    AMREX_ALWAYS_ASSERT(pottemp == theta_inp_profile_tmp[0]);
                    AMREX_ALWAYS_ASSERT(qv*amrex::Real(0.001) == qv_inp_profile_tmp[0]);
                    U_inp_profile_tmp[0] = U;
                    V_inp_profile_tmp[0] = V;
                } else {
                    AMREX_ALWAYS_ASSERT(z > z_inp_profile_tmp[z_inp_profile_tmp.size()-1]);
                    z_inp_profile_tmp.push_back(z);

                    theta_inp_profile_tmp.push_back(pottemp);
                    qv_inp_profile_tmp.push_back(qv*amrex::Real(0.001));
                    U_inp_profile_tmp.push_back(U);
                    V_inp_profile_tmp.push_back(V);
                    if (z >= ztop_val) break;
                }
            }

            const int NumInputLevels = z_inp_profile_tmp.size();
            z_inp_profile[time_slot][0]     = z_bottom;
            sounding_potential_temp[time_slot][0] = theta_inp_profile_tmp[0];
            sounding_vapor_mix[time_slot][0]    = qv_inp_profile_tmp[0];
            sounding_vel_x[time_slot][0]     = U_inp_profile_tmp[0];
            sounding_vel_y[time_slot][0]     = V_inp_profile_tmp[0];
            for (int k=0; k < Nz; ++k) {
                z_inp_profile[time_slot][k+1] = half_value * (level_heights_stag[k] + level_heights_stag[k+1]);
                sounding_potential_temp[time_slot][k+1] = lerp_1d(z_inp_profile_tmp.dataPtr(), theta_inp_profile_tmp.dataPtr(), z_inp_profile[time_slot][k+1], NumInputLevels);
                   sounding_vapor_mix[time_slot][k+1] = lerp_1d(z_inp_profile_tmp.dataPtr(),    qv_inp_profile_tmp.dataPtr(), z_inp_profile[time_slot][k+1], NumInputLevels);
                    sounding_vel_x[time_slot][k+1] = lerp_1d(z_inp_profile_tmp.dataPtr(),     U_inp_profile_tmp.dataPtr(), z_inp_profile[time_slot][k+1], NumInputLevels);
                    sounding_vel_y[time_slot][k+1] = lerp_1d(z_inp_profile_tmp.dataPtr(),     V_inp_profile_tmp.dataPtr(), z_inp_profile[time_slot][k+1], NumInputLevels);
            }
            z_inp_profile[time_slot][Nz+1]     = ztop_val;
            sounding_potential_temp[time_slot][Nz+1] = lerp_1d(z_inp_profile_tmp.dataPtr(), theta_inp_profile_tmp.dataPtr(), ztop_val, NumInputLevels);
               sounding_vapor_mix[time_slot][Nz+1] = lerp_1d(z_inp_profile_tmp.dataPtr(),    qv_inp_profile_tmp.dataPtr(), ztop_val, NumInputLevels);
                sounding_vel_x[time_slot][Nz+1] = lerp_1d(z_inp_profile_tmp.dataPtr(),     U_inp_profile_tmp.dataPtr(), ztop_val, NumInputLevels);
                sounding_vel_y[time_slot][Nz+1] = lerp_1d(z_inp_profile_tmp.dataPtr(),     V_inp_profile_tmp.dataPtr(), ztop_val, NumInputLevels);
        }

        amrex::Print() << "Successfully read the " << time_slot << "th sounding_file file..." << std::endl;
        input_profile_reader.close();

        stage_to_device(time_slot);
    }

    void integrate_density_pressure (int time_slot)
    {
        const int NumInputLevels = size(time_slot);
        integrated_pressure.resize(NumInputLevels);
        integrated_dry_density.resize(NumInputLevels);

          integrated_pressure[0] = ref_surface_pressure;
        integrated_dry_density[0] = getRhoFromThetaPressure(theta_ref_sounding,
                                              ref_surface_pressure,
                                              dry_r_over_spheat,
                                              qv_ref_sounding);

        amrex::Print() << "parametric snd_profile init: surface dry air density = "
                       << std::setprecision(15)
                       << integrated_dry_density[0] << " kg/m^3" << std::endl;



        amrex::Real dz, F, C;
        amrex::Real Temp_hi;
        amrex::Real moist_density_hi, moist_density_lo;
        for (int k=1; k < size(time_slot); ++k)
        {
            dz = z_inp_profile[time_slot][k] - z_inp_profile[time_slot][k-1];

            moist_density_lo = integrated_dry_density[k-1] * (one + sounding_vapor_mix[time_slot][k-1]);
            C  = -integrated_pressure[k-1] + half_value*moist_density_lo*GRAVITY_ACCEL*dz;

            integrated_pressure[k]   = integrated_pressure[k-1];
            Temp_hi          = getTempFromPressureTheta(integrated_pressure[k], sounding_potential_temp[time_slot][k], dry_r_over_spheat);
            integrated_dry_density[k] = getRhoFromThetaPressure(sounding_potential_temp[time_slot][k],
                                                  integrated_pressure[k],
                                                  dry_r_over_spheat,
                                                  sounding_vapor_mix[time_slot][k]);
            moist_density_hi = integrated_dry_density[k] * (one + sounding_vapor_mix[time_slot][k]);
            F = integrated_pressure[k] + half_value*moist_density_hi*GRAVITY_ACCEL*dz + C;

            bool preserve_theta = true;
            HydrostaticUtils::Hydrostatic_layer_solve(dry_r_over_spheat, dz,
                                         GRAVITY_ACCEL, C, sounding_potential_temp[time_slot][k], Temp_hi,
                                         sounding_vapor_mix[time_slot][k], sounding_vapor_mix[time_slot][k],
                                         integrated_pressure[k], integrated_dry_density[k], F, preserve_theta);

        }

        stage_to_device(time_slot);
    }

    void integrate_density_pressure_isentropic (int time_slot)
    {
        const int NumInputLevels = size(time_slot);
        integrated_pressure.resize(NumInputLevels);
        integrated_dry_density.resize(NumInputLevels);

        integrated_pressure[0]   = ref_surface_pressure;
        integrated_dry_density[0] = getRhoFromThetaPressure(theta_ref_sounding,
                                              ref_surface_pressure,
                                              dry_r_over_spheat,
                                              qv_ref_sounding);

        const amrex::Real th0 = theta_ref_sounding;
        const amrex::Real p0_kappa = std::pow(p_0, (Gamma-1)/Gamma);

        amrex::Print() << "thetauniform snd_profile init: surface dry air density = "
                       << std::setprecision(15)
                       << integrated_dry_density[0] << " kg/m^3" << std::endl;


        amrex::Real dz;
        for (int k=1; k < size(time_slot); ++k)
        {
            dz = z_inp_profile[time_slot][k] - z_inp_profile[time_slot][k-1];

            amrex::Real mean_qv = (exclude_vapor) ? zero : half_value*(sounding_vapor_mix[time_slot][k-1] + sounding_vapor_mix[time_slot][k]);
            amrex::Real theta_moist_mean = th0 * (one + vapor_over_dry_r * mean_qv);
            amrex::Real p_lower_kappa = std::pow(integrated_pressure[k-1], (Gamma-1)/Gamma);
            integrated_pressure[k] = (Gamma-1)/Gamma *
                (-GRAVITY_ACCEL * p0_kappa / (R_d * theta_moist_mean) * (1 + mean_qv) * dz
                 + Gamma/(Gamma-1) * p_lower_kappa);
            integrated_pressure[k] = std::pow(integrated_pressure[k], Gamma / (Gamma-1));


            integrated_dry_density[k] = getRhoFromThetaPressure(sounding_potential_temp[time_slot][k],
                                                  integrated_pressure[k],
                                                  dry_r_over_spheat,
                                                  sounding_vapor_mix[time_slot][k]);

        }

        stage_to_device(time_slot);
    }

    void stage_to_device (int time_slot)
    {
        const int NumInputLevels = size(time_slot);
        z_inp_profile_d[time_slot].resize(NumInputLevels);
        theta_inp_profile_d[time_slot].resize(NumInputLevels);
        qv_inp_profile_d[time_slot].resize(NumInputLevels);
        U_inp_profile_d[time_slot].resize(NumInputLevels);
        V_inp_profile_d[time_slot].resize(NumInputLevels);

        if (NumInputLevels > 0) {
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             z_inp_profile[time_slot].begin(), z_inp_profile[time_slot].end(),
                             z_inp_profile_d[time_slot].begin());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             sounding_potential_temp[time_slot].begin(), sounding_potential_temp[time_slot].end(),
                             theta_inp_profile_d[time_slot].begin());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             sounding_vapor_mix[time_slot].begin(), sounding_vapor_mix[time_slot].end(),
                             qv_inp_profile_d[time_slot].begin());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             sounding_vel_x[time_slot].begin(), sounding_vel_x[time_slot].end(),
                             U_inp_profile_d[time_slot].begin());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             sounding_vel_y[time_slot].begin(), sounding_vel_y[time_slot].end(),
                             V_inp_profile_d[time_slot].begin());
        }

        if (integrated_dry_density.size() > 0)
        {
            rho_inp_profile_d.resize(size(time_slot)+2);
            p_inp_profile_d.resize(size(time_slot)+2);
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             integrated_dry_density.begin(), integrated_dry_density.end(),
                             rho_inp_profile_d.begin());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                             integrated_pressure.begin(), integrated_pressure.end(),
                             p_inp_profile_d.begin());
        }
    }

    int size (int time_slot) const
    {
        AMREX_ALWAYS_ASSERT(z_inp_profile[time_slot].size() == sounding_potential_temp[time_slot].size());
        AMREX_ALWAYS_ASSERT(z_inp_profile[time_slot].size() == sounding_vapor_mix[time_slot].size());
        AMREX_ALWAYS_ASSERT(z_inp_profile[time_slot].size() == sounding_vel_x[time_slot].size());
        AMREX_ALWAYS_ASSERT(z_inp_profile[time_slot].size() == sounding_vel_y[time_slot].size());
        return z_inp_profile[time_slot].size();
    }

    void shift_times_to_start (amrex::Real start_time)
    {
        for (int i = 0; i < n_profile_times; i++)
        {
            input_profile_time[i] += start_time;
        }
    }

    int ntimes;

    amrex::Real nudging_timescale = amrex::Real(5.0);
    bool wind_relative_to_terrain{false};
    bool theta_relative_to_terrain{false};

    amrex::Vector<std::string> input_profile_file = {};
    amrex::Vector<amrex::Real> input_profile_time = {};
    int n_profile_files = 0;
    int n_profile_times = 0;

    bool exclude_vapor{false};

    amrex::Real ref_surface_pressure, theta_ref_sounding, qv_ref_sounding;
    bool has_reference_surface{false};

    static constexpr amrex::Real surface_pressure_tolerance = amrex::Real(1.e-6);

    static constexpr amrex::Real surface_match_tolerance =
        amrex::Real(16.0) * std::numeric_limits<amrex::Real>::epsilon();

    static bool surface_values_agree (amrex::Real a, amrex::Real b)
    {
        return std::abs(a - b) <= surface_match_tolerance * std::max(std::abs(a), std::abs(b));
    }

    amrex::Vector<amrex::Vector<amrex::Real>> z_inp_profile, sounding_potential_temp, sounding_vapor_mix, sounding_vel_x, sounding_vel_y;

    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> z_inp_profile_d, theta_inp_profile_d, qv_inp_profile_d, U_inp_profile_d, V_inp_profile_d;

    amrex::Vector<amrex::Real> integrated_pressure;
    amrex::Vector<amrex::Real> integrated_dry_density;
    amrex::Gpu::DeviceVector<amrex::Real> p_inp_profile_d, rho_inp_profile_d;
};

#endif
