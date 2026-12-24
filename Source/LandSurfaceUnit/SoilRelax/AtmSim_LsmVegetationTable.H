#ifndef ATMSIM_LAND_VEGETATION_TABLE_H_
#define ATMSIM_LAND_VEGETATION_TABLE_H_


#include <AMReX_REAL.H>

#include <cstdio>
#include <string>

#include <AtmSim_EpochTime.H>

struct LandVegetationParams
{
    amrex::Real stoma_res_min;
    amrex::Real rgl;
    amrex::Real hs;
    amrex::Real opt_temp;
    amrex::Real stoma_res_max;
    amrex::Real z0;
    amrex::Real lai[12];
};

inline constexpr int land_veg_category_count = 20;

[[nodiscard]] inline const LandVegetationParams*
vegetation_category_params (int category) noexcept
{
    static constexpr LandVegetationParams table[land_veg_category_count] = {
        {amrex::Real(125.0), amrex::Real(30.0), amrex::Real(47.35), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(1.09),
         {amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0), amrex::Real(4.0)}},
        {amrex::Real(150.0), amrex::Real(30.0), amrex::Real(41.69), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(1.10),
         {amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5), amrex::Real(4.5)}},
        {amrex::Real(150.0), amrex::Real(30.0), amrex::Real(47.35), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.85),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.6), amrex::Real(1.2), amrex::Real(2.0), amrex::Real(2.6), amrex::Real(1.7), amrex::Real(1.0), amrex::Real(0.5), amrex::Real(0.2), amrex::Real(0.0)}},
        {amrex::Real(100.0), amrex::Real(30.0), amrex::Real(54.53), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.80),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.3), amrex::Real(1.2), amrex::Real(3.0), amrex::Real(4.7), amrex::Real(4.5), amrex::Real(3.4), amrex::Real(1.2), amrex::Real(0.3), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(125.0), amrex::Real(30.0), amrex::Real(51.93), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.80),
         {amrex::Real(2.0), amrex::Real(2.0), amrex::Real(2.2), amrex::Real(2.6), amrex::Real(3.5), amrex::Real(4.3), amrex::Real(4.3), amrex::Real(3.7), amrex::Real(2.6), amrex::Real(2.2), amrex::Real(2.0), amrex::Real(2.0)}},
        {amrex::Real(300.0), amrex::Real(100.0), amrex::Real(42.00), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.20),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.3), amrex::Real(0.9), amrex::Real(2.2), amrex::Real(3.5), amrex::Real(3.5), amrex::Real(2.5), amrex::Real(0.9), amrex::Real(0.3), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(170.0), amrex::Real(100.0), amrex::Real(39.18), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.06),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.2), amrex::Real(0.6), amrex::Real(1.5), amrex::Real(2.3), amrex::Real(2.3), amrex::Real(1.7), amrex::Real(0.6), amrex::Real(0.2), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(300.0), amrex::Real(100.0), amrex::Real(42.00), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.60),
         {amrex::Real(0.2), amrex::Real(0.2), amrex::Real(0.4), amrex::Real(1.0), amrex::Real(2.4), amrex::Real(4.1), amrex::Real(4.1), amrex::Real(2.7), amrex::Real(1.0), amrex::Real(0.4), amrex::Real(0.2), amrex::Real(0.2)}},
        {amrex::Real(70.0), amrex::Real(65.0), amrex::Real(54.53), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.50),
         {amrex::Real(0.3), amrex::Real(0.3), amrex::Real(0.5), amrex::Real(0.8), amrex::Real(1.8), amrex::Real(3.6), amrex::Real(3.8), amrex::Real(2.1), amrex::Real(0.9), amrex::Real(0.5), amrex::Real(0.3), amrex::Real(0.3)}},
        {amrex::Real(40.0), amrex::Real(100.0), amrex::Real(36.35), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.12),
         {amrex::Real(0.4), amrex::Real(0.5), amrex::Real(0.6), amrex::Real(0.7), amrex::Real(1.2), amrex::Real(3.0), amrex::Real(3.5), amrex::Real(1.5), amrex::Real(0.7), amrex::Real(0.6), amrex::Real(0.5), amrex::Real(0.4)}},
        {amrex::Real(70.0), amrex::Real(65.0), amrex::Real(55.97), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.30),
         {amrex::Real(0.2), amrex::Real(0.3), amrex::Real(0.3), amrex::Real(0.5), amrex::Real(1.5), amrex::Real(2.9), amrex::Real(3.5), amrex::Real(2.7), amrex::Real(1.2), amrex::Real(0.3), amrex::Real(0.3), amrex::Real(0.2)}},
        {amrex::Real(40.0), amrex::Real(100.0), amrex::Real(36.25), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.15),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(1.0), amrex::Real(2.0), amrex::Real(3.0), amrex::Real(3.0), amrex::Real(1.5), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(200.0), amrex::Real(999.0), amrex::Real(999.0), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(1.00),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(40.0), amrex::Real(100.0), amrex::Real(36.25), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.14),
         {amrex::Real(0.2), amrex::Real(0.3), amrex::Real(0.3), amrex::Real(0.4), amrex::Real(1.1), amrex::Real(2.5), amrex::Real(3.2), amrex::Real(2.2), amrex::Real(1.1), amrex::Real(0.3), amrex::Real(0.3), amrex::Real(0.2)}},
        {amrex::Real(999.0), amrex::Real(999.0), amrex::Real(999.0), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.00),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(999.0), amrex::Real(999.0), amrex::Real(999.0), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.00),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(100.0), amrex::Real(30.0), amrex::Real(51.75), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.00),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0)}},
        {amrex::Real(150.0), amrex::Real(100.0), amrex::Real(42.00), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.30),
         {amrex::Real(1.0), amrex::Real(1.0), amrex::Real(1.1), amrex::Real(1.3), amrex::Real(1.7), amrex::Real(2.1), amrex::Real(2.1), amrex::Real(1.8), amrex::Real(1.3), amrex::Real(1.1), amrex::Real(1.0), amrex::Real(1.0)}},
        {amrex::Real(150.0), amrex::Real(100.0), amrex::Real(42.00), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.20),
         {amrex::Real(0.6), amrex::Real(0.6), amrex::Real(0.7), amrex::Real(0.8), amrex::Real(1.2), amrex::Real(1.8), amrex::Real(1.8), amrex::Real(1.3), amrex::Real(0.8), amrex::Real(0.7), amrex::Real(0.6), amrex::Real(0.6)}},
        {amrex::Real(200.0), amrex::Real(100.0), amrex::Real(42.00), amrex::Real(298.0), amrex::Real(5000.0), amrex::Real(0.03),
         {amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0), amrex::Real(0.0)}},
    };
    if (category < 1 || category > land_veg_category_count) { return nullptr; }
    return &table[category - 1];
}

[[nodiscard]] inline bool
vegetation_has_canopy (const LandVegetationParams& params) noexcept
{
    for (const amrex::Real lai : params.lai) {
        if (lai > amrex::Real(0.0)) { return true; }
    }
    return false;
}

[[nodiscard]] inline amrex::Real
canopy_leaf_area_index (const LandVegetationParams& params, amrex::Real day,
                        amrex::Real year_length_days, bool southern_hemisphere) noexcept
{
    amrex::Real d = day;
    if (southern_hemisphere) {
        d = d + amrex::Real(0.5) * year_length_days;
        while (d >= year_length_days) { d -= year_length_days; }
    }
    const amrex::Real month = amrex::Real(12.0) * d / year_length_days;
    int m1 = static_cast<int>(month + amrex::Real(0.5));
    int m2 = m1 + 1;
    const amrex::Real w1 = (static_cast<amrex::Real>(m1) + amrex::Real(0.5)) - month;
    const amrex::Real w2 = amrex::Real(1.0) - w1;
    if (m1 < 1)  { m1 = 12; }
    if (m2 > 12) { m2 = 1; }
    return w1 * params.lai[m1 - 1] + w2 * params.lai[m2 - 1];
}

[[nodiscard]] inline bool
datetime_day_of_year (const std::string& datetime, amrex::Real& day,
                    amrex::Real& year_length_days)
{
    int year = 0, month = 0, day_of_month = 0, hour_of_day = 0, minute = 0;
    double second = 0.0;
    const int n = std::sscanf(datetime.c_str(), "%d-%d-%d %d:%d:%lf",
                              &year, &month, &day_of_month, &hour_of_day, &minute, &second);
    if (n < 3 || month < 1 || month > 12) { return false; }
    if (n < 4) { hour_of_day = 0; }
    if (n < 5) { minute = 0; }
    if (n < 6) { second = 0.0; }
    const bool is_leap_year = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    const int days_per_month[12] = {31, is_leap_year ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (day_of_month < 1 || day_of_month > days_per_month[month - 1] || hour_of_day < 0 || hour_of_day > 23 ||
        minute < 0 || minute > 59 || second < 0.0 || second > 60.0) {
        return false;
    }
    int whole = day_of_month - 1;
    for (int m = 0; m < month - 1; ++m) { whole += days_per_month[m]; }
    day = static_cast<amrex::Real>(whole) +
          static_cast<amrex::Real>((hour_of_day * 3600.0 + minute * 60.0 + second) / 86400.0);
    year_length_days = is_leap_year ? amrex::Real(366) : amrex::Real(365);
    return true;
}

[[nodiscard]] inline bool
canopy_lai_at_date (const LandVegetationParams& params, double unix_seconds,
                           bool southern_hemisphere, amrex::Real& lai, std::string& date)
{
    date = formatStamp(unix_seconds, "%Y-%m-%d %H:%M:%S", false);
    amrex::Real day = 0.0, year_length_days = 0.0;
    if (!datetime_day_of_year(date, day, year_length_days)) { return false; }
    lai = canopy_leaf_area_index(params, day, year_length_days, southern_hemisphere);
    return true;
}

#endif
