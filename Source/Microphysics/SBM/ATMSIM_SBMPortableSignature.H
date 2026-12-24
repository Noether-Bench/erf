#ifndef ATMSIM_SBM_PORTABLE_SIGNATURE_H_
#define ATMSIM_SBM_PORTABLE_SIGNATURE_H_

#include <AMReX_REAL.H>

#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>

namespace atmsim_sbm {

template <typename T>
std::string portable_decimal (const T value)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.setf(std::ios_base::scientific, std::ios_base::floatfield);
    out << std::setprecision(std::numeric_limits<T>::max_digits10) << value;
    return out.str();
}

inline std::string portable_real (const amrex::Real value,
                                   const bool nan_means_unbounded = false)
{
    if (nan_means_unbounded && std::isnan(value)) return "unbounded";
    return portable_decimal(value);
}

}

#endif
