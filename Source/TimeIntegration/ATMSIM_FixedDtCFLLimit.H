#ifndef ATMSIM_FIXED_DT_CFL_LIMIT_H_
#define ATMSIM_FIXED_DT_CFL_LIMIT_H_

#include <AMReX_Algorithm.H>
#include <AMReX_BoxArray.H>
#include <AMReX_REAL.H>

inline double
Courant_Bound_From_Cfl (double cfl)
{
    return amrex::min(cfl, 0.8);
}

inline double
Courant_Shrink_Factor (double pinned_dt, double courant_rate, double cfl)
{
    if (pinned_dt <= 0.0 || courant_rate <= 0.0 || cfl <= 0.0) { return 1.0; }
    const double limit   = Courant_Bound_From_Cfl(cfl);
    const double cfl_number = pinned_dt * courant_rate;
    if (cfl_number <= limit * (1.0 + 1.e-10)) { return 1.0; }
    return limit / cfl_number;
}

inline bool
Same_Box_Layout (const amrex::BoxArray& a, const amrex::BoxArray& b)
{
    if (a == b) { return true; }
    return a.numPts() == b.numPts() && (a.empty() || a.contains(b, true));
}

#endif
