#ifndef ATMSIM_OBSRELAXKERNEL_H_
#define ATMSIM_OBSRELAXKERNEL_H_

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace obs_relax {

struct ObsRelaxView
{
    int station_count = 0;
    const amrex::Real* x = nullptr;
    const amrex::Real* y = nullptr;
    const int*         agl = nullptr;
    const int*         offset = nullptr;
    const int*         count = nullptr;
    const amrex::Real* z = nullptr;
    const amrex::Real* mean = nullptr;
    const amrex::Real* sigma = nullptr;

    amrex::Real inv_horiz_sq = amrex::Real(0.0);
    amrex::Real inv_vert_sq = amrex::Real(0.0);
    amrex::Real max_scaled_dist2 = amrex::Real(0.0);
    amrex::Real band_scale = amrex::Real(0.0);
    amrex::Real inv_relax_time = amrex::Real(0.0);
    amrex::Real peak_rate = amrex::Real(0.0);

    amrex::Real periodic_len_x = amrex::Real(0.0);
    amrex::Real periodic_len_y = amrex::Real(0.0);
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
wrapped_separation (amrex::Real d, amrex::Real L) noexcept
{
    if (L > amrex::Real(0.0)) {
        d -= L * amrex::Math::round(d / L);
    }
    return d;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
obs_relax_tendency (const ObsRelaxView& v, int comp,
                      amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real z_ground_mf,
                      amrex::Real phi) noexcept
{
    amrex::Real wsum_local  = amrex::Real(0.0);
    amrex::Real sum_weighted = amrex::Real(0.0);

    for (int s = 0; s < v.station_count; ++s)
    {
        const int idx = comp*v.station_count + s;
        const int n = v.count[idx];
        if (n == 0) { continue; }
        const int o = v.offset[idx];

        const amrex::Real h   = (v.agl[s] != 0) ? (z - z_ground_mf) : z;
        const amrex::Real zlo = v.z[o];
        const amrex::Real zhi = v.z[o+n-1];
        const amrex::Real d   = (h < zlo) ? (zlo - h) : ((h > zhi) ? (h - zhi) : amrex::Real(0.0));
        const amrex::Real dxs = wrapped_separation(x - v.x[s], v.periodic_len_x);
        const amrex::Real dys = wrapped_separation(y - v.y[s], v.periodic_len_y);
        const amrex::Real q   = (dxs*dxs + dys*dys) * v.inv_horiz_sq + d*d * v.inv_vert_sq;
        if (q > v.max_scaled_dist2) { continue; }
        const amrex::Real w = std::exp(amrex::Real(-0.25) * q);

        amrex::Real mean, sig;
        if (h <= zlo) {
            mean = v.mean[o];
            sig  = v.sigma[o];
        } else if (h >= zhi) {
            mean = v.mean[o+n-1];
            sig  = v.sigma[o+n-1];
        } else {
            int k = o;
            while (v.z[k+1] < h) { ++k; }
            const amrex::Real f = (h - v.z[k]) / (v.z[k+1] - v.z[k]);
            mean = (amrex::Real(1.0) - f) * v.mean[k]  + f * v.mean[k+1];
            sig  = (amrex::Real(1.0) - f) * v.sigma[k] + f * v.sigma[k+1];
        }

        const amrex::Real band   = v.band_scale * sig;
        const amrex::Real target = amrex::min(amrex::max(phi, mean - band), mean + band);

        wsum_local  += w;
        sum_weighted += w * target;
    }

    if (wsum_local <= amrex::Real(0.0)) { return amrex::Real(0.0); }

    const amrex::Real weighted_target = sum_weighted / wsum_local;
    const amrex::Real rate = amrex::min(amrex::min(wsum_local, amrex::Real(1.0)) * v.inv_relax_time, v.peak_rate);
    return -rate * (phi - weighted_target);
}

}

#endif
