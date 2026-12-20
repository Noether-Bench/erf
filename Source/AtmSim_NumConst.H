
#ifndef ATMSIM_NUMERICAL_CONSTANTS_H_
#define ATMSIM_NUMERICAL_CONSTANTS_H_

#include <limits>

#include <AMReX_REAL.H>

constexpr amrex::Real zero         = amrex::Real(0.0);
constexpr amrex::Real one          = amrex::Real(1.0);
constexpr amrex::Real two          = amrex::Real(2.0);
constexpr amrex::Real three        = amrex::Real(3.0);
constexpr amrex::Real four         = amrex::Real(4.0);

constexpr amrex::Real half_value       = amrex::Real(0.5);
constexpr amrex::Real third        = amrex::Real(1.0/3.0);
constexpr amrex::Real fourth       = amrex::Real(0.25);
constexpr amrex::Real eight_over_three  = amrex::Real(8.0/3.0);

constexpr amrex::Real PI           = amrex::Real(3.14159265358979323846264338327950288);
constexpr amrex::Real PiHalf       = PI/two;
constexpr amrex::Real sphere_volume_factor = four/three*PI;

constexpr amrex::Real machine_epsilon     = std::numeric_limits<amrex::Real>::epsilon();

#endif
