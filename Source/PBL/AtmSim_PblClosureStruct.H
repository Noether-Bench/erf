#ifndef ATMSIM_MYNN_STRUCT_H_
#define ATMSIM_MYNN_STRUCT_H_

#include <AMReX_Enum.H>

#include "AtmSim_Constants.H"

AMREX_ENUM(MYNNLengthConfig, LEGACY_2009, ReducedLengthScale);

struct MYNNStabilityFuncs {
    amrex::Real SM;
    amrex::Real SH;
    amrex::Real SQ;
};

struct MYNNClosureParams {

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    MYNNStabilityFuncs evaluate_stability_funcs (const amrex::Real GM,
                                                 const amrex::Real GH,
                                                 const amrex::Real realizability_factor = one) const
    {
        amrex::Real alpha_squared = realizability_factor * realizability_factor;

        amrex::Real stab_term1 = one  -  three * alpha_squared * A2 * B2 * (1-C3) * GH;
        amrex::Real stab_term2 = one  -  amrex::Real(9.0) * alpha_squared * A1 * A2 * (1-C2) * GH;
        amrex::Real stab_term3 = stab_term1 +  amrex::Real(9.0) * alpha_squared * A2 * A2 * (1-C2) * (1-C5) * GH;
        amrex::Real stab_term4 = stab_term1 - amrex::Real(12.0) * alpha_squared * A1 * A2 * (1-C2) * GH;
        amrex::Real stab_term5 =         amrex::Real(6.0) * alpha_squared * A1 * A1 * GM;

        amrex::Real D = stab_term2*stab_term4 + stab_term5*stab_term3;
        MYNNStabilityFuncs S;
        S.SM = realizability_factor * A1 * (stab_term3 - 3*C1*stab_term4) / D;
        S.SH = realizability_factor * A2 * (stab_term2 + 3*C1*stab_term5) / D;
        S.SQ = stab_moist_factor  * S.SM;
        return S;
    }

    amrex::Real A1 = amrex::Real(1.18);
    amrex::Real A2 = amrex::Real(0.665);
    amrex::Real B1 = amrex::Real(24.0);
    amrex::Real B2 = amrex::Real(15.0);
    amrex::Real C1 = amrex::Real(0.137);
    amrex::Real C2 = amrex::Real(0.75);
    amrex::Real C3 = amrex::Real(0.352);
    amrex::Real C4 = zero;
    amrex::Real C5 = amrex::Real(0.2);

    amrex::Real stab_moist_factor = three;

    amrex::Real stab_mom_min = zero;
    amrex::Real stab_mom_max = sentinel_large_value;
    amrex::Real stab_heat_min = zero;
    amrex::Real stab_heat_max = amrex::Real(4);
    amrex::Real stab_moist_min = zero;
    amrex::Real stab_moist_max = stab_moist_factor * stab_heat_max;

    MYNNLengthConfig config = MYNNLengthConfig::LEGACY_2009;

    amrex::Real turb_len_coef = amrex::Real(0.23);

    bool use_surface_mixlen = false;
};

struct MYNNRichardsonClosure {
    void compute_closure_coeffs (amrex::Real init_stab_coef_first,
                      amrex::Real init_stab_coef_second,
                      amrex::Real B1,
                      amrex::Real B2,
                      amrex::Real C1,
                      amrex::Real C2,
                      amrex::Real C3,
                      amrex::Real  ,
                      amrex::Real C5)
    {
        A1 = init_stab_coef_first;
        A2 = init_stab_coef_second;
        countergrad_coef2 = (two*A1*(three-two*C2) + B2*(one-C3)) / B1;
        F1  = B1*(countergrad_coef1-C1) + two*A1*(three-two*C2) + three*A2*(one-C2)*(one-C5);
        F2  = B1*(countergrad_coef1+countergrad_coef2) - three*A1*(one-C2);
        Rf1 = B1*(countergrad_coef1-C1) / F1;
        Rf2 = B1*countergrad_coef1 / F2;
        Rfc = countergrad_coef1 / (countergrad_coef1 + countergrad_coef2);
        Ri1 = half_value*A2*F2/(A1*F1);
        Ri2 = half_value*Rf1/Ri1;
        Ri3 = (two*Rf2-Rf1)/Ri1;

        initialized = true;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real compute_flux_richardson (const amrex::Real GM, const amrex::Real GH) const
    {
        AMREX_ASSERT(initialized);
        amrex::Real lGM = std::copysign(std::max(std::fabs(GM),eps),GM);
        amrex::Real Ri  = -GH/lGM;
        return Ri1*(Ri + Ri2 - std::sqrt(Ri*Ri - Ri3*Ri + Ri2*Ri2));
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real heat_stability_func (const amrex::Real Rf) const
    {
        AMREX_ASSERT(initialized);
        return three*A2*(countergrad_coef1+countergrad_coef2)*(Rfc-Rf)/(one-Rf);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real mom_stability_func (const amrex::Real Rf) const
    {
        AMREX_ASSERT(initialized);
        return A1*F1/(A2*F2) * (Rf1-Rf) / (Rf2-Rf) * heat_stability_func(Rf);
    }

    bool initialized{false};

    amrex::Real A1, A2;
    amrex::Real F1, F2;
    const amrex::Real countergrad_coef1 = amrex::Real(0.235);
    amrex::Real countergrad_coef2;
    amrex::Real Rf1, Rf2, Rfc;
    amrex::Real Ri1, Ri2, Ri3;

    const amrex::Real eps = std::numeric_limits<amrex::Real>::epsilon();
};
#endif
