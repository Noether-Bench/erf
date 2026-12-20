#ifndef ATMSIM_FOREST_UTILS_H_
#define ATMSIM_FOREST_UTILS_H_

#include <cmath>
#include <sstream>
#include <string>

#include <AMReX_REAL.H>

namespace atmsim_forest_utils {

inline std::string
check_coord_columns (bool has_x_coord, bool has_y_coord,
                                bool has_longitude, bool has_latitude,
                                const std::string& source)
{
    if (has_x_coord != has_y_coord) {
        return source + " must provide both projected Cartesian x and y coordinate variables";
    }
    if (!has_x_coord && (has_longitude || has_latitude)) {
        return source + " provides lon/lat coordinates, but projected Cartesian x/y are required; "
               "no lon/lat-to-Cartesian projection is applied";
    }
    if (!has_x_coord) {
        return source + " must provide projected Cartesian x and y coordinate variables";
    }
    return {};
}

inline std::string
validate_leafmax (const amrex::Real leaf_area_peak, const std::string& source)
{
    if (std::isfinite(static_cast<double>(leaf_area_peak)) &&
        leaf_area_peak >= amrex::Real(0.0) && leaf_area_peak < amrex::Real(1.0)) {
        return {};
    }

    std::ostringstream message;
    message << source << " must satisfy 0 <= leaf_area_peak < 1 (got " << leaf_area_peak << ")";
    return message.str();
}

}

#endif
