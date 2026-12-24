#ifndef ATMSIM_METGRID_LAND_UTILS_H_
#define ATMSIM_METGRID_LAND_UTILS_H_

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <string>

namespace gridded_land_utils {

constexpr int lsm_soil_layers = 4;
constexpr amrex::Real soil_layer_thickness[lsm_soil_layers] = {amrex::Real(0.1), amrex::Real(0.3),
                                              amrex::Real(0.6), amrex::Real(1.0)};

inline amrex::Real
linear_profile_at_depth (const amrex::Vector<amrex::Real>& z_source,
                 const amrex::Vector<amrex::Real>& source_values,
                 amrex::Real z)
{
    const int n = z_source.size();
    if (z <= z_source[0])   { return source_values[0]; }
    if (z >= z_source[n-1]) { return source_values[n-1]; }
    int m = 0;
    while (z > z_source[m+1]) { ++m; }
    const amrex::Real w = (z - z_source[m]) / (z_source[m+1] - z_source[m]);
    return (amrex::Real(1.0) - w) * source_values[m] + w * source_values[m+1];
}

inline void
monthly_blend_weights (const std::string& date, int& m0, int& m1, amrex::Real& w1)
{
    const int year  = std::stoi(date.substr(0,4));
    const int month = std::stoi(date.substr(5,2));
    const int day   = std::stoi(date.substr(8,2));
    const int hour_of_day  = std::stoi(date.substr(11,2));

    const bool is_leap_year = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    const int month_day_counts[12] = {31, is_leap_year ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

    amrex::Real mid[12];
    int start = 0;
    for (int m = 0; m < 12; ++m) {
        mid[m] = amrex::Real(start + 14);
        start += month_day_counts[m];
    }
    const int year_length_days = start;
    int doy = day - 1;
    for (int m = 0; m < month-1; ++m) { doy += month_day_counts[m]; }
    const amrex::Real t = amrex::Real(doy) + amrex::Real(hour_of_day) / amrex::Real(24.0);

    if (t < mid[0] || t >= mid[11]) {
        m0 = 11;
        m1 = 0;
        const amrex::Real t0 = mid[11];
        const amrex::Real t1 = mid[0] + amrex::Real(year_length_days);
        const amrex::Real tt = (t < mid[0]) ? t + amrex::Real(year_length_days) : t;
        w1 = (tt - t0) / (t1 - t0);
    } else {
        m0 = 0;
        while (t >= mid[m0+1]) { ++m0; }
        m1 = m0 + 1;
        w1 = (t - mid[m0]) / (mid[m1] - mid[m0]);
    }
}

}

#endif
