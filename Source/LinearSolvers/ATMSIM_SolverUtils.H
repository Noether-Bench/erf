#ifndef ATMSIM_SOLVER_UTILS_H_
#define ATMSIM_SOLVER_UTILS_H_

#include "AMReX_LO_BCTYPES.H"

using namespace amrex;

inline Array<LinOpBCType,AMREX_SPACEDIM>
build_lo_poisson_bc (Geometry const& lev_geom,
                      Array<std::string,2*AMREX_SPACEDIM> proj_face_bc_labels)
{
    amrex::Array<amrex::LinOpBCType,AMREX_SPACEDIM> r;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if ( lev_geom.isPeriodic(dir) )
        {
            r[dir] = LinOpBCType::Periodic;
        } else {
            auto bc_type = proj_face_bc_labels[Orientation(dir,Orientation::low)];
            if (!(bc_type == "Outflow" || bc_type == "Open")) {
                r[dir] = LinOpBCType::Neumann;
            } else {
                r[dir] = LinOpBCType::Dirichlet;
            }
        }
    }
    return r;
}

inline Array<LinOpBCType,AMREX_SPACEDIM>
build_hi_poisson_bc (Geometry const& lev_geom,
                      Array<std::string,2*AMREX_SPACEDIM> proj_face_bc_labels)
{
    amrex::Array<amrex::LinOpBCType,AMREX_SPACEDIM> r;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if ( lev_geom.isPeriodic(dir) )
        {
            r[dir] = LinOpBCType::Periodic;
        } else {
            auto bc_type = proj_face_bc_labels[Orientation(dir,Orientation::high)];
            if (bc_type == "Outflow" || bc_type == "Open") {
                r[dir] = LinOpBCType::Dirichlet;
            } else {
                r[dir] = LinOpBCType::Neumann;
            }
        }
    }
    return r;
}

#endif
