#ifndef ATMSIM_LOADRAWICFILE_H_
#define ATMSIM_LOADRAWICFILE_H_

#include <array>
#include <fstream>
#include <limits>

#include "AtmSim_StateData.H"


inline void
LoadRawIcFile (const std::string filename,
                    amrex::Vector<amrex::Real>& lat_host,
                    amrex::Vector<amrex::Real>& lon_host,
                    amrex::Vector<amrex::Real>& x_coord_host,
                    amrex::Vector<amrex::Real>& y_coord_host,
                    amrex::Vector<amrex::Real>& z_coord_host,
                    amrex::Vector<amrex::Real>& rho_center,
                    amrex::Vector<amrex::Real>& u_wind_host,
                    amrex::Vector<amrex::Real>& v_wind_host,
                    amrex::Vector<amrex::Real>& w_wind_host,
                    amrex::Vector<amrex::Real>& theta_vec_h,
                    amrex::Vector<amrex::Real>& vap_profile_h,
                    amrex::Vector<amrex::Real>& cloud_liq_host,
                    amrex::Vector<amrex::Real>& rain_host)
{
    int nx = 0, ny = 0, nz = 0, data_count = 0;
    float value;

    std::ifstream infile(filename, std::ios::binary);
    if (!infile) {
        amrex::Abort("Error: Could not open file " + filename);
    }

    auto read_value_or_abort = [&](auto& dest, const std::string& sampled_var_name) {
        infile.read(reinterpret_cast<char*>(&dest), sizeof(dest));
        if (!infile) {
            amrex::Abort("Error reading " + sampled_var_name + " from " + filename);
        }
    };

    auto read_float_block = [&](amrex::Vector<amrex::Real>& dest,
                                 amrex::Long count,
                                 const std::string& sampled_var_name)
    {
        if (count < 0) {
            amrex::Abort("Error: negative element count for " + sampled_var_name + " in " + filename);
        }

        dest.reserve(dest.size() + count);
        for (amrex::Long idx = 0; idx < count; ++idx) {
            read_value_or_abort(value, sampled_var_name);
            dest.emplace_back(value);
        }
    };

    read_value_or_abort(nx, "nx");
    read_value_or_abort(ny, "ny");
    read_value_or_abort(nz, "nz");
    read_value_or_abort(data_count, "data_count");

    if (nx <= 0 || ny <= 0 || nz <= 0) {
        amrex::Abort("Error: invalid user_spec binary dimensions in " + filename);
    }

    if (data_count < 0 || data_count > 8) {
        amrex::Abort("Error: unsupported number of data fields in " + filename);
    }

    constexpr amrex::Long max_elem_count = std::numeric_limits<amrex::Long>::max()
                                    / static_cast<amrex::Long>(sizeof(float));
    const amrex::Long nxy = static_cast<amrex::Long>(nx) * ny;
    if (nz > max_elem_count / nxy) {
        amrex::Abort("Error: user_spec binary dimensions too large in " + filename);
    }
    const amrex::Long nxyz = nxy * nz;

    amrex::Long nvalues = 2*nxy + nx + ny + nz;
    if (nvalues > max_elem_count || (data_count > 0 && nxyz > (max_elem_count - nvalues) / data_count)) {
        amrex::Abort("Error: user_spec binary dimensions too large in " + filename);
    }
    nvalues += data_count * nxyz;

    const auto payload_start = infile.tellg();
    infile.seekg(0, std::ios::end);
    const auto payload_bytes = static_cast<amrex::Long>(infile.tellg() - payload_start);
    infile.seekg(payload_start);
    if (!infile || payload_bytes < nvalues * static_cast<amrex::Long>(sizeof(float))) {
        amrex::Abort("Error: " + filename + " is shorter than its dimensions say");
    }

    read_float_block(lat_host, nxy, "geo_latitude");
    read_float_block(lon_host, nxy, "geo_longitude");
    read_float_block(x_coord_host, nx, "x coordinates");
    read_float_block(y_coord_host, ny, "y coordinates");
    read_float_block(z_coord_host, nz, "z coordinates");

    std::array<amrex::Vector<amrex::Real>*, 8> field_ptr_array = {
        &rho_center, &u_wind_host, &v_wind_host, &w_wind_host, &theta_vec_h, &vap_profile_h, &cloud_liq_host, &rain_host
    };

    for (int idx = 0; idx < data_count; ++idx) {
        read_float_block(*field_ptr_array[idx], nxyz,
                          "data field " + std::to_string(idx));
    }
}
#endif
