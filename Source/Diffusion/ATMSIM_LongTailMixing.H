#ifndef ATMSIM_LONG_TAIL_MIXING_H_
#define ATMSIM_LONG_TAIL_MIXING_H_

#include <cmath>
#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>

namespace tail_mixing {

constexpr amrex::Real b = amrex::Real(5.0);
constexpr amrex::Real d = amrex::Real(1.0);

struct MixingCoeffs
{
    amrex::Real Km = amrex::Real(0.0);
    amrex::Real Kh = amrex::Real(0.0);
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
MixingCoeffs
tail_mix_coeffs (amrex::Real lambda, amrex::Real kappa, amrex::Real z,
               amrex::Real N2, amrex::Real S) noexcept
{
    MixingCoeffs K;
    if (!(lambda > amrex::Real(0.0)) || !(N2 > amrex::Real(0.0)) ||
        !(S > amrex::Real(0.0)) || !(z > amrex::Real(0.0))) {
        return K;
    }
    const amrex::Real Ri   = N2 / (S * S);
    if (!(Ri < amrex::Real(1.0e30))) {
        return K;
    }
    const amrex::Real l    = amrex::Real(1.0) / (amrex::Real(1.0) / (kappa * z) + amrex::Real(1.0) / lambda);
    const amrex::Real q    = std::sqrt(amrex::Real(1.0) + d * Ri);
    const amrex::Real base = l * l * S;
    K.Km = base / (amrex::Real(1.0) + amrex::Real(2.0) * b * Ri / q);
    K.Kh = base / (amrex::Real(1.0) + amrex::Real(2.0) * b * Ri * q);
    return K;
}

}

#endif
