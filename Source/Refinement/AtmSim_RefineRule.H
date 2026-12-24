#ifndef ATMSIM_REFINE_RULE_H_
#define ATMSIM_REFINE_RULE_H_

#include <AMReX_REAL.H>
#include <AMReX_RealBox.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <limits>
#include <string>

struct FieldTest
{
    enum struct Test { Greater, Less, NeighborJumpAbove };

    std::string field;
    Test test = Test::Greater;

    amrex::Vector<amrex::Real> values;

    [[nodiscard]] amrex::Real threshold (int lev) const {
        return values[std::min(lev, static_cast<int>(values.size())-1)];
    }
};

struct RefineRule
{
    std::string name;

    amrex::Vector<FieldTest> conditions;

    bool conjunctive = true;

    amrex::RealBox real_box;

    enum struct ZBasis {
        Grid,
        Physical,
        AboveSurface
    };

    ZBasis vert_basis = ZBasis::Grid;
    amrex::RealBox unshifted_box;

    int max_level = 1000;
    amrex::Real min_time = std::numeric_limits<amrex::Real>::lowest();
    amrex::Real max_time = std::numeric_limits<amrex::Real>::max();

    [[nodiscard]] bool is_in_window (int lev, amrex::Real time) const {
        return (lev >= 0) && (lev < max_level) && (time >= min_time) && (time <= max_time);
    }
};

#endif
