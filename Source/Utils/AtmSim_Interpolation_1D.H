#ifndef Interpolation_1D_H
#define Interpolation_1D_H

#include <AMReX_BLassert.H>
#include <AMReX_REAL.H>
#include "AtmSim_Constants.H"


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real lerp_1d (const amrex::Real* alpha, const amrex::Real* beta,
                            const amrex::Real alpha_query, const int alpha_count)
{
    amrex::Real beta_result = sentinel_large_value;

    AMREX_ASSERT(alpha_count >= 1);

    if (alpha_count == 1) {
        return beta[0];
    }

    for (int i = 0; i < alpha_count; ++i) {
        if (alpha[i] == alpha_query) {
            beta_result = beta[i];
            return beta_result;
        }
    }

    amrex::Real alpha_lowest = alpha[0];
    amrex::Real slope_factor_max = alpha[alpha_count-1];
    if (alpha_query >= alpha_lowest && alpha_query <= slope_factor_max)
    {
        for (int i = 0; i < alpha_count - 1; ++i)
        {
            if (alpha_query >= alpha[i] && alpha_query <= alpha[i + 1])
            {
                amrex::Real y0 = beta[i];
                amrex::Real y1 = beta[i + 1];
                amrex::Real x = alpha_query;
                amrex::Real x0 = alpha[i];
                amrex::Real x1 = alpha[i + 1];
                beta_result = y0 + (y1 - y0)*(x - x0) / (x1 - x0);
                return beta_result;
            }
        }
    }
    else
    {
        int i = 0;
        if (alpha_query > slope_factor_max)
        {
            i = alpha_count-2;
        }
        else if (alpha_query >= alpha_lowest)
        {
            amrex::Abort("lerp_1d: we shouldn't be here!");
        }

        amrex::Real y0 = beta[i];
        amrex::Real y1 = beta[i + 1];
        amrex::Real x = alpha_query;
        amrex::Real x0 = alpha[i];
        amrex::Real x1 = alpha[i + 1];
        beta_result = y0 + ((x - x0) / (x1 - x0)) * (y1 - y0);
        return beta_result;
    }

    return beta_result;
}

AMREX_FORCE_INLINE
void
refine_profile_1d (amrex::Vector<amrex::Real>& z_new_vec,
                           const amrex::Vector<amrex::Real>& z_orig_vec,
                           int subdivisions,
                           bool to_centers=false)
{
    const int Nz = z_orig_vec.size();
    const int refined_count = subdivisions*(Nz-1) + 1;
    if (to_centers) {
        AMREX_ALWAYS_ASSERT(z_new_vec.size() == refined_count-1);
    } else {
        AMREX_ALWAYS_ASSERT(z_new_vec.size() == refined_count);
    }
    amrex::Vector<amrex::Real> z_stag(refined_count);
    for (int k=0; k < Nz; ++k) {
        z_stag[subdivisions*k] = z_orig_vec[k];
    }
    if (subdivisions > 1) {
        for (int k=0; k < Nz-1; ++k) {
            amrex::Real z1 = z_orig_vec[k];
            amrex::Real dz = z_orig_vec[k+1] - z1;
            for (int koff=1; koff < subdivisions; ++koff) {
                z_stag[subdivisions*k + koff] = amrex::Real(koff)/subdivisions * dz + z1;
            }
        }
    }
    if (to_centers) {
        for (int k=0; k < refined_count-1; ++k) {
            z_new_vec[k] = half_value*(z_stag[k] + z_stag[k+1]);
        }
    } else {
        z_new_vec = z_stag;
    }
}
#endif
