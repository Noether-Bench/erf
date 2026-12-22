#ifndef ATMSIM_TERRAIN_FILE_CHECKS_H_
#define ATMSIM_TERRAIN_FILE_CHECKS_H_


#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include "ATMSIM_TerrainRateBounds.H"

#include <cmath>
#include <string>

#include <AMReX_Print.H>

#include <sstream>
#include <type_traits>

template <typename T>
T atmsim_get_single_value (std::istream& is, int n, const std::string& fname)
{
  T r = 0;
  std::string line;
  if (std::getline(is, line)) {
    std::stringstream ss(line);
    ss >> r;
    if (ss.fail()) {
      amrex::Abort("Terrain file " + fname + ": line " + std::to_string(n)
                   + " is not a number: '" + line + "'");
    }
    std::string extra;
    if (ss >> extra) {
      if (std::is_integral_v<T> && (extra[0] == '.' || extra[0] == 'e' || extra[0] == 'E')) {
        amrex::Abort("Terrain file " + fname + ": line " + std::to_string(n) + " must be a whole"
                     + " number (nx or ny): '" + line + "'");
      }
      amrex::Abort("Terrain file " + fname + ": line " + std::to_string(n) + " has text after"
                   + " the value: '" + line + "'; the file has one value per line, with no"
                   + " other text");
    }
  } else if (n <= 2) {
    amrex::Abort("Terrain file " + fname + ": the file ends at line " + std::to_string(n-1)
                 + "; lines 1 and 2 must give nx and ny");
  } else {
    amrex::Abort("Terrain file " + fname + ": the file ends at line " + std::to_string(n-1)
                 + ", but nx and ny ask for nx + ny + nx*ny values after them");
  }
  return r;
}

namespace atmsim_terrain_file {

struct ElevationGrid
{
    int nx = 0;
    int ny = 0;
    amrex::Vector<amrex::Real> x, y, z;
};

const ElevationGrid&
load_height_table (const std::string& fname, bool is_gridded_table,
                 const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& prob_lo,
                 const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& prob_hi,
                 bool require_full_coverage = true,
                 const amrex::Array<bool,2>& periodic = {false, false});

std::string
PadToPeriodicDomain (ElevationGrid& t,
                   const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& prob_lo,
                   const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& prob_hi,
                   const amrex::Array<bool,2>& periodic,
                   std::string& note);

std::string
DescribeGridProblem (bool is_gridded_table, int nx, int ny,
              const amrex::Vector<amrex::Real>& x,
              const amrex::Vector<amrex::Real>& y,
              const amrex::Vector<amrex::Real>& z,
              const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& prob_lo,
              const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& prob_hi,
              bool require_full_coverage = true);

std::string
DescribeGridSummary (const std::string& fname, bool is_gridded_table, int nx, int ny,
              const amrex::Vector<amrex::Real>& x,
              const amrex::Vector<amrex::Real>& y,
              const amrex::Vector<amrex::Real>& z);

constexpr amrex::Real open_face_slope_limit = amrex::Real(0.3);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
CellSlopeNorm (int i, int j, int k, const amrex::Array4<const amrex::Real>& z_node_heights,
                  amrex::Real mfx, amrex::Real mfy, amrex::Real dxinv, amrex::Real dyinv) noexcept
{
    const TerrainCellExtents d = ComputeTerrainCellDiffs(i, j, k, z_node_heights);
    const amrex::Real hx = mfx * dxinv * d.dx_span;
    const amrex::Real hy = mfy * dyinv * d.dy_span;
    return std::sqrt(hx*hx + hy*hy);
}

amrex::Array<amrex::Real,4>
EdgeBandSlopes (const amrex::MultiFab& z_phys_nd, const amrex::MultiFab& mf_scale_x,
                const amrex::MultiFab& mf_scale_y, const amrex::Geometry& geom, int band);

std::string
OpenEdgeSlopeWarning (int lev, int band,
                      const amrex::Array<amrex::Real,4>& slopes,
                      const amrex::Array<bool,4>& open,
                      const amrex::Array<std::string,4>& face_bc_tags);

}

#endif
