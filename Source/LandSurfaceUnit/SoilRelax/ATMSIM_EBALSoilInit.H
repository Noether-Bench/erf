#ifndef ATMSIM_EBAL_SOIL_INIT_H_
#define ATMSIM_EBAL_SOIL_INIT_H_

#include <limits>

#include <AMReX_INT.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>
#include <AMReX_iMultiFab.H>


constexpr amrex::Real ebal_soil_depth_rel_tol = amrex::Real(1.0e-5);

constexpr amrex::Real ebal_soil_value_rel_tol =
    (amrex::Real(1.0e-6) > amrex::Real(10.0) * std::numeric_limits<amrex::Real>::epsilon())
        ? amrex::Real(1.0e-6)
        : amrex::Real(10.0) * std::numeric_limits<amrex::Real>::epsilon();

[[nodiscard]] bool
ebal_soil_layer_weights (const amrex::Vector<amrex::Real>& slab_depth, amrex::Real depth,
                        amrex::Vector<amrex::Real>& weights);

struct EBALSoilInitReport
{
    amrex::Long set_count = 0;
    amrex::Long refused_count = 0;
    amrex::Real q_min = 0;
    amrex::Real q_max = 0;
    amrex::Real refused_moisture_max = 0;
};

[[nodiscard]] EBALSoilInitReport
ebal_init_soil_moisture_from_file (amrex::MultiFab& q, const amrex::MultiFab& loaded_wetness_field,
                                  const amrex::Vector<amrex::Real>& weights,
                                  const amrex::iMultiFab* land_flag_map,
                                  amrex::Real q_lo, amrex::Real q_hi);

#endif
