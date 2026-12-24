#ifndef ATMSIM_IBEBAL_SLAB_H
#define ATMSIM_IBEBAL_SLAB_H

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>

namespace ibebal {

constexpr int SLAB_LAYER_CAP = 32;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real advance_slab_fixed_surface (amrex::Real* T, amrex::Real top_boundary_temp, amrex::Real T_int,
                                    amrex::Real k, amrex::Real vol_heat_cap, amrex::Real dz,
                                    amrex::Real dt, int N)
{
    if (N < 1 || N > SLAB_LAYER_CAP) return 0.0;
    const amrex::Real Fourier = k * dt / (vol_heat_cap * dz * dz);
    amrex::Real alpha[SLAB_LAYER_CAP], gamma[SLAB_LAYER_CAP];
    {
        const amrex::Real b0 = 1.0 + 2.0 * Fourier + ((N > 1) ? Fourier : 2.0 * Fourier);
        const amrex::Real c0 = (N > 1) ? -Fourier : 0.0;
        const amrex::Real d0 = T[0] + 2.0 * Fourier * top_boundary_temp + ((N > 1) ? 0.0 : 2.0 * Fourier * T_int);
        alpha[0] = c0 / b0;
        gamma[0] = d0 / b0;
    }
    for (int l = 1; l < N - 1; ++l) {
        const amrex::Real a = -Fourier, b = 1.0 + 2.0 * Fourier, c = -Fourier;
        const amrex::Real bm = b - a * alpha[l - 1];
        gamma[l] = (T[l] - a * gamma[l - 1]) / bm;
        alpha[l] = c / bm;
    }
    if (N > 1) {
        const int l = N - 1;
        const amrex::Real a = -Fourier, b = 1.0 + Fourier + 2.0 * Fourier;
        const amrex::Real bm = b - a * alpha[l - 1];
        gamma[l] = (T[l] + 2.0 * Fourier * T_int - a * gamma[l - 1]) / bm;
        alpha[l] = 0.0;
    }
    T[N - 1] = gamma[N - 1];
    for (int l = N - 2; l >= 0; --l) { T[l] = gamma[l] - alpha[l] * T[l + 1]; }
    return 2.0 * k * (top_boundary_temp - T[0]) / dz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void slab_surface_response (const amrex::Real* T, amrex::Real T_int,
                         amrex::Real k, amrex::Real vol_heat_cap, amrex::Real dz,
                         amrex::Real dt, int N, amrex::Real& a, amrex::Real& b)
{
    if (N < 1 || N > SLAB_LAYER_CAP) { a = 0.0; b = 0.0; return; }
    amrex::Real W[SLAB_LAYER_CAP] = {};
    for (int l = 0; l < N; ++l) { W[l] = T[l]; }
    const amrex::Real G0 = advance_slab_fixed_surface(W, 0.0, T_int, k, vol_heat_cap, dz, dt, N);
    for (int l = 0; l < N; ++l) { W[l] = T[l]; }
    const amrex::Real G1 = advance_slab_fixed_surface(W, 1.0, T_int, k, vol_heat_cap, dz, dt, N);
    a = G1 - G0;
    b = -G0;
}

}

#endif
