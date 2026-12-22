#ifndef ATMSIM_INFLOW_PROFILE_H_
#define ATMSIM_INFLOW_PROFILE_H_


#include <istream>
#include <string>

#include <AMReX_Array4.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>
#include <AMReX_TableData.H>
#include <AMReX_Vector.H>

struct InflowTable
{
    bool active    = false;
    bool has_potential_temp = false;
    bool has_turb_kinetic   = false;
    std::string source;

    amrex::Vector<amrex::Real> z, u, v, pottemp, tke;

    amrex::Gpu::DeviceVector<amrex::Real> z_d, u_d, v_d, pot_temp_prof_d, turb_energy_d;

    void push_profile_to_gpu ();
};

struct InflowWallModel
{
    amrex::Real speed      = amrex::Real(-1.0);
    amrex::Real height     = amrex::Real(10.0);
    amrex::Real direction  = amrex::Real(270.0);
    amrex::Real z0         = amrex::Real(0.1);
    amrex::Real speed_cap  = amrex::Real(-1.0);
    amrex::Real tke_height_scale = amrex::Real(700.0);
    amrex::Real turb_visc_coeff_base       = amrex::Real(0.5562);
};

std::string parse_inflow_table (std::istream& is, InflowTable& prof);

void load_inflow_table_file (const std::string& fname, InflowTable& prof);

std::string build_wall_model_profile (const InflowWallModel& p, amrex::Real ztop_val, InflowTable& prof);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
lerp_profile_value (const amrex::Real zq,
                    const amrex::Table1D<const amrex::Real>& z,
                    const amrex::Table1D<const amrex::Real>& f) noexcept
{
    const int n = z.end;
    if (zq <= z(0))   { return f(0); }
    if (zq >= z(n-1)) { return f(n-1); }
    int lo = 0;
    int hi = n - 1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (z(mid) <= zq) { lo = mid; } else { hi = mid; }
    }
    const amrex::Real w = (zq - z(lo)) / (z(hi) - z(lo));
    return f(lo) + w * (f(hi) - f(lo));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
terrain_relative_height (const int k, const int klo,
                     const amrex::Array4<const amrex::Real>& z_node_heights,
                     int ilo, int ihi, int jlo, int jhi) noexcept
{
    const auto lo = amrex::lbound(z_node_heights);
    const auto hi = amrex::ubound(z_node_heights);
    ilo = amrex::max(lo.x, amrex::min(ilo, hi.x));
    ihi = amrex::max(lo.x, amrex::min(ihi, hi.x));
    jlo = amrex::max(lo.y, amrex::min(jlo, hi.y));
    jhi = amrex::max(lo.y, amrex::min(jhi, hi.y));
    const int kc = amrex::max(lo.z, amrex::min(k,   hi.z - 1));
    const int kg = amrex::max(lo.z, amrex::min(klo, hi.z));
    amrex::Real sum = amrex::Real(0.0);
    int count = 0;
    for (int j = jlo; j <= jhi; ++j) {
        for (int i = ilo; i <= ihi; ++i) {
            sum += amrex::Real(0.5) * (z_node_heights(i,j,kc) + z_node_heights(i,j,kc+1)) - z_node_heights(i,j,kg);
            ++count;
        }
    }
    return sum / static_cast<amrex::Real>(count);
}

#endif
