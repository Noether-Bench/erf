#ifndef ATMSIM_CLOUD_CHAMBER_WALL_DT_GUARD_H_
#define ATMSIM_CLOUD_CHAMBER_WALL_DT_GUARD_H_

#include <AMReX.H>
#include <AMReX_Print.H>
#include <AMReX_REAL.H>

#include <ostream>

namespace atmsim_cloud_chamber_wall_dt_guard {

inline bool
fixed_dt_too_large (double pinned_dt, double wall_dt_limit) noexcept
{
    return pinned_dt > 0.0 && pinned_dt > wall_dt_limit;
}

inline void
check_fixed_dt_limit (int level, double pinned_dt, double wall_dt_limit,
                        amrex::Real peak_wall_rate)
{
    if (!fixed_dt_too_large(pinned_dt, wall_dt_limit)) { return; }

    amrex::Print() << "CondenseVapor Chamber wall-transfer timestep violation at level "
                   << level
                   << ": pinned_dt=" << pinned_dt
                   << ", wall_dt_limit=" << wall_dt_limit
                   << ", peak_wall_rate=" << peak_wall_rate << std::endl;
    amrex::Abort(
        "CondenseVapor Chamber wall-transfer timestep exceeds dt_wall = 0.5 / peak_wall_rate");
}

}

#endif
