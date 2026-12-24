#ifndef ATMSIM_EBAL_SKIN_INIT_H_
#define ATMSIM_EBAL_SKIN_INIT_H_

#include <limits>
#include <AMReX_Algorithm.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_INT.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_iMultiFab.H>


[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
ebal_skin_init_usable (const amrex::Real temperature, const amrex::Real temp_lo,
                      const amrex::Real temp_hi) noexcept
{
    const auto single_precision_limit = static_cast<amrex::Real>(std::numeric_limits<float>::max());
    const amrex::Real lo = (amrex::Math::abs(temp_lo) <= single_precision_limit)
        ? amrex::min(temp_lo, static_cast<amrex::Real>(static_cast<float>(temp_lo))) : temp_lo;
    const amrex::Real hi = (amrex::Math::abs(temp_hi) <= single_precision_limit)
        ? amrex::max(temp_hi, static_cast<amrex::Real>(static_cast<float>(temp_hi))) : temp_hi;
    return amrex::Math::isfinite(temperature) && temperature >= lo && temperature <= hi;
}

struct EBALSkinInitReport
{
    amrex::Long set_count = 0;
    amrex::Long refused_count = 0;
    amrex::Real temp_min = 0;
    amrex::Real t_exit_top = 0;
};

[[nodiscard]] EBALSkinInitReport
ebal_init_skin_from_file (amrex::MultiFab& t_sfc_mf, const amrex::MultiFab& skin_read_src,
                         const amrex::iMultiFab* land_flag_map, amrex::Real temp_lo, amrex::Real temp_hi);

#endif
