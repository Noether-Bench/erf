#ifndef ATMSIM_LSFORCE_DATA_H_
#define ATMSIM_LSFORCE_DATA_H_

#include <string>
#include <iostream>
#include <sstream>
#include <fstream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>
#include <AMReX_Geometry.H>

#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_NumConst.H>
#include <AtmSim_Interpolation_1D.H>
#include <AtmSim_HSEUtils.H>
#include <AtmSim_SoundingInput.H>

struct LsForceData {
public:
    LsForceData ()
    {
        amrex::ParmParse pp("sim");
        pp.queryAdd("forcing_timescale", tau_lsforce);
        pp.queryAdd("large_scale_forcing_file", lsforce_file);
    }

    int count_columns (std::string &str)
    {
        std::istringstream iss(str);
        std::string tmp;
        int ncols = 0;
        while (iss >> tmp) {
            ncols+= 1;
        }
        return ncols;
    }


    void load_forcing_file ()
    {
        amrex::Print() << "  Opening LSF file '" << lsforce_file << "'" << std::endl;
        std::ifstream ifs(lsforce_file);
        if (!ifs.is_open())
        {
            amrex::Error("Error opening input forcing file " + lsforce_file);
        }

        std::string line;

        amrex::Vector<amrex::Real> height_in, pressure_in, temp_in, q_in, u_wind_in, v_wind_in, vert_vel_in;

        if (!std::getline(ifs, line)) {
            amrex::Error("Empty input forcing file " + lsforce_file);
        }
        AMREX_ALWAYS_ASSERT(count_columns(line) == 7);

        num_forcing_times = 0;
        nz_lsforce = 0;

        amrex::Real series_origin_day = zero;

        amrex::Real sfc_press;
        while(std::getline(ifs, line)) {
            std::istringstream iss(line);

            int col_total = count_columns(line);

            if (col_total == 6)
            {

                std::string time_text, level_text, pressure_text;
                iss >> time_text >> level_text >> pressure_text;
                amrex::Real time = std::stod(time_text);
                int nlev = std::stoi(level_text);
                sfc_press = std::stod(pressure_text);

                if (num_forcing_times == 0)
                {
                    series_origin_day = time;
                }
                time = (time - series_origin_day) * amrex::Real(86400.0);

                if (times_lsforce.size() > 0 && time != times_lsforce.back())
                {
                    AMREX_ALWAYS_ASSERT(height_in.size() == nz_lsforce + 1);
                    z_lsforce.push_back(height_in);
                    p_lsforce.push_back(pressure_in);
                    t_lsforce.push_back(temp_in);
                    q_lsforce.push_back(q_in);
                    u_lsforce.push_back(u_wind_in);
                    v_lsforce.push_back(v_wind_in);
                    w_lsforce.push_back(vert_vel_in);

                    height_in.clear();
                    pressure_in.clear();
                    temp_in.clear();
                    q_in.clear();
                    u_wind_in.clear();
                    v_wind_in.clear();
                    vert_vel_in.clear();
                }

                times_lsforce.push_back(time);
                num_forcing_times++;

                sfc_press *= amrex::Real(100.0);
                if (nz_lsforce == 0)
                {
                    nz_lsforce = nlev;
                } else {
                    AMREX_ALWAYS_ASSERT(nlev == nz_lsforce);
                }

                height_in.push_back(zero);
                pressure_in.push_back(sfc_press);
                temp_in.push_back(zero);
                q_in.push_back(zero);
                u_wind_in.push_back(zero);
                v_wind_in.push_back(zero);
                vert_vel_in.push_back(zero);
            }
            else if (col_total == 7)
            {
                amrex::Real z, p, tls, qls, uls, vls, wls;
                if (!(iss >> z >> p >> tls >> qls >> uls >> vls >> wls)) {
                    amrex::Error("could not parse forcing level: " + line);
                }

                if (z < zero) {
                    use_height_grid = false;
                }

                height_in.push_back(z);
                pressure_in.push_back(p * amrex::Real(100.0));
                temp_in.push_back(tls);
                q_in.push_back(qls);
                u_wind_in.push_back(uls);
                v_wind_in.push_back(vls);
                vert_vel_in.push_back(wls);
            }
            else {
                amrex::Error("unexpected line in input file: " + line);
            }
        }

        ifs.close();

        AMREX_ALWAYS_ASSERT(height_in.size() == nz_lsforce + 1);
        z_lsforce.push_back(height_in);
        p_lsforce.push_back(pressure_in);
        t_lsforce.push_back(temp_in);
        q_lsforce.push_back(q_in);
        u_lsforce.push_back(u_wind_in);
        v_lsforce.push_back(v_wind_in);
        w_lsforce.push_back(vert_vel_in);

        num_forcing_times = times_lsforce.size();
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(z_lsforce.size() == num_forcing_times,
                                         "repeated timestamp in the large-scale forcing file");
        amrex::Print() << "  Read " << nz_lsforce << " levels at " << num_forcing_times << " times" << std::endl;

        if (log_details && !times_lsforce.empty()) {
            const int i = 0;
            amrex::Print() << " LSF at time = " << times_lsforce[i] << std::endl;
            for (int lev = 0; lev < nz_lsforce + 1; lev++)
            {
                amrex::Print() << "   level " << lev << ": z = " << z_lsforce[i][lev] << " p = " << p_lsforce[i][lev] << " tls = "
                               << t_lsforce[i][lev] << " qls = " << q_lsforce[i][lev] << " uls = " << u_lsforce[i][lev] << " vls = "
                               << v_lsforce[i][lev] << " wls = " << w_lsforce[i][lev] << std::endl;
            }
        }
    }


    void
    resample_forcing (const amrex::GeometryData &geom,
                    const amrex::Vector<amrex::Real>& level_heights_stag,
                    const InputProfileData &snd_profile)
    {
        const int klo = 0;
        const int khi = geom.Domain().bigEnd()[AMREX_SPACEDIM-1];
        const int Nz = geom.Domain().size()[AMREX_SPACEDIM-1];
        const amrex::Real dz = geom.CellSize()[AMREX_SPACEDIM-1];

        const bool terrain_enabled = (level_heights_stag.size() > 0);
        const amrex::Real z_bottom = (terrain_enabled) ? level_heights_stag[klo]   : geom.ProbLo(AMREX_SPACEDIM-1);
        const amrex::Real ztop_val = (terrain_enabled) ? level_heights_stag[khi+1] : geom.ProbHi(AMREX_SPACEDIM-1);

        AMREX_ALWAYS_ASSERT(num_forcing_times == static_cast<int>(times_lsforce.size()));
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(use_height_grid || static_cast<int>(snd_profile.integrated_pressure.size()) >= Nz+1,
            "a large-scale forcing file on pressure levels needs the input snd_profile integrated "
            "hydrostatically on the same grid (sim.sounding_profile_type = Parametric or ThetaUniform)");

        z_int_lsforce.resize(num_forcing_times);
        t_int_lsforce.resize(num_forcing_times);
        q_int_lsforce.resize(num_forcing_times);
        u_int_lsforce.resize(num_forcing_times);
        v_int_lsforce.resize(num_forcing_times);
        w_int_lsforce.resize(num_forcing_times);

        z_int_lsforce_d.resize(num_forcing_times);
        t_int_lsforce_d.resize(num_forcing_times);
        q_int_lsforce_d.resize(num_forcing_times);
        u_int_lsforce_d.resize(num_forcing_times);
        v_int_lsforce_d.resize(num_forcing_times);
        w_int_lsforce_d.resize(num_forcing_times);
        for (int time_slot = 0; time_slot < num_forcing_times; time_slot++)
        {
            z_int_lsforce[time_slot].resize(Nz+1);
            t_int_lsforce[time_slot].resize(Nz+1);
            q_int_lsforce[time_slot].resize(Nz+1);
            u_int_lsforce[time_slot].resize(Nz+1);
            v_int_lsforce[time_slot].resize(Nz+1);
            w_int_lsforce[time_slot].resize(Nz+1);

            for (int k = 0; k < Nz; k++)
            {
                z_int_lsforce[time_slot][k] = (terrain_enabled) ? half_value * (level_heights_stag[k] + level_heights_stag[k+1])
                                                    : z_bottom + (k + half_value) * dz;

                bool set = false;
                for (int lk = 1; lk < nz_lsforce + 1; lk++)
                {
                    bool within_interval = use_height_grid
                        ? (z_int_lsforce[time_slot][k] <= z_lsforce[time_slot][lk])
                        : (snd_profile.integrated_pressure[k+1] >= p_lsforce[time_slot][lk]);

                    if (within_interval)
                    {
                        const auto& coord_lsforce = use_height_grid ? z_lsforce[time_slot] : p_lsforce[time_slot];
                        amrex::Real level_coord = use_height_grid ? z_int_lsforce[time_slot][k] : snd_profile.integrated_pressure[k+1];
                        amrex::Real coef = (level_coord - coord_lsforce[lk - 1]) / (coord_lsforce[lk] - coord_lsforce[lk - 1]);

                        t_int_lsforce[time_slot][k] = t_lsforce[time_slot][lk - 1] + (t_lsforce[time_slot][lk] - t_lsforce[time_slot][lk-1])*coef;
                        q_int_lsforce[time_slot][k] = q_lsforce[time_slot][lk - 1] + (q_lsforce[time_slot][lk] - q_lsforce[time_slot][lk-1])*coef;
                        u_int_lsforce[time_slot][k] = u_lsforce[time_slot][lk - 1] + (u_lsforce[time_slot][lk] - u_lsforce[time_slot][lk-1])*coef;
                        v_int_lsforce[time_slot][k] = v_lsforce[time_slot][lk - 1] + (v_lsforce[time_slot][lk] - v_lsforce[time_slot][lk-1])*coef;
                        w_int_lsforce[time_slot][k] = w_lsforce[time_slot][lk - 1] + (w_lsforce[time_slot][lk] - w_lsforce[time_slot][lk-1])*coef;
                        set = true;
                        break;
                    }
                }

                if (set) {
                    continue;
                }

                t_int_lsforce[time_slot][k] = zero;
                q_int_lsforce[time_slot][k] = zero;
                u_int_lsforce[time_slot][k] = (k > 0) ? u_int_lsforce[time_slot][k-1] : zero;
                v_int_lsforce[time_slot][k] = (k > 0) ? v_int_lsforce[time_slot][k-1] : zero;
                w_int_lsforce[time_slot][k] = zero;
            }

            z_int_lsforce[time_slot][Nz] = ztop_val;
            t_int_lsforce[time_slot][Nz] = zero;
            q_int_lsforce[time_slot][Nz] = zero;
            u_int_lsforce[time_slot][Nz] = u_int_lsforce[time_slot][Nz-1];
            v_int_lsforce[time_slot][Nz] = v_int_lsforce[time_slot][Nz-1];
            w_int_lsforce[time_slot][Nz] = zero;

            stage_to_device(time_slot);
        }

        if (log_details && !times_lsforce.empty()) {
            const int i = 0;
            amrex::Print() << " INTERPOLATED LSF at time = " << times_lsforce[i] << std::endl;
            for (int k = 0; k <= Nz; k++)
            {
                amrex::Print() << "   level " << k << ": z = " << z_int_lsforce[i][k] << " tls = " << t_int_lsforce[i][k]
                               << " qls = " << q_int_lsforce[i][k] << " uls = " << u_int_lsforce[i][k] << " vls = "
                               << v_int_lsforce[i][k] << " wls = " << w_int_lsforce[i][k] << std::endl;
            }
        }
    }

    void
    locate_time_weights (const amrex::Real& time,
                             int& curr,
                             int& next,
                             amrex::Real& weight_curr,
                             amrex::Real& weight_next) const
    {
        curr = 0;
        next = 0;
        weight_curr = one;
        weight_next = zero;

        for (int nt = 1; nt < num_forcing_times; nt++)
        {
            if (time > times_lsforce[nt])
            {
                curr = nt;
            }
        }

        if (curr == num_forcing_times - 1)
        {
            next = num_forcing_times - 1;
            weight_curr = one;
            weight_next = zero;
        } else {
            next = curr + 1;
            weight_next = (time - times_lsforce[curr]) / (times_lsforce[next] - times_lsforce[curr]);
            weight_curr = (one - weight_next);
        }
    }

    void stage_to_device (int time_slot)
    {
        const int nz = z_int_lsforce[time_slot].size();
        z_int_lsforce_d[time_slot].resize(nz);
        t_int_lsforce_d[time_slot].resize(nz);
        q_int_lsforce_d[time_slot].resize(nz);
        u_int_lsforce_d[time_slot].resize(nz);
        v_int_lsforce_d[time_slot].resize(nz);
        w_int_lsforce_d[time_slot].resize(nz);

        if (nz == 0) { return; }

        amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                         z_int_lsforce[time_slot].begin(), z_int_lsforce[time_slot].end(),
                         z_int_lsforce_d[time_slot].begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                         t_int_lsforce[time_slot].begin(), t_int_lsforce[time_slot].end(),
                         t_int_lsforce_d[time_slot].begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                         q_int_lsforce[time_slot].begin(), q_int_lsforce[time_slot].end(),
                         q_int_lsforce_d[time_slot].begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                         u_int_lsforce[time_slot].begin(), u_int_lsforce[time_slot].end(),
                         u_int_lsforce_d[time_slot].begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                         v_int_lsforce[time_slot].begin(), v_int_lsforce[time_slot].end(),
                         v_int_lsforce_d[time_slot].begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,
                         w_int_lsforce[time_slot].begin(), w_int_lsforce[time_slot].end(),
                         w_int_lsforce_d[time_slot].begin());
    }

    amrex::Real tau_lsforce = zero;
    std::string lsforce_file = "";

    bool use_height_grid = true;

    bool log_details = false;

    using ProfileSeries = amrex::Vector<amrex::Vector<amrex::Real>>;

    int nz_lsforce = -1;
    int num_forcing_times = -1;
    amrex::Vector<amrex::Real> times_lsforce;
    ProfileSeries z_lsforce;
    ProfileSeries p_lsforce;
    ProfileSeries t_lsforce;
    ProfileSeries q_lsforce;
    ProfileSeries u_lsforce;
    ProfileSeries v_lsforce;
    ProfileSeries w_lsforce;

    ProfileSeries z_int_lsforce;
    ProfileSeries t_int_lsforce;
    ProfileSeries q_int_lsforce;
    ProfileSeries u_int_lsforce;
    ProfileSeries v_int_lsforce;
    ProfileSeries w_int_lsforce;

    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> z_int_lsforce_d, t_int_lsforce_d, q_int_lsforce_d, u_int_lsforce_d, v_int_lsforce_d, w_int_lsforce_d;

};
#endif
