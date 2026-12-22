#ifndef ATMSIM_UTILS_CONVECTIVE_SCALE_H_
#define ATMSIM_UTILS_CONVECTIVE_SCALE_H_

#include <AtmSim_Constants.H>

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
pblh_is_valid (const amrex::Real& bl_height)
{
    return bl_height < amrex::Real(0.5) * sentinel_large_value;
}


AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
calc_conv_vel (const amrex::Real& ust,
            const amrex::Real& tst,
            const amrex::Real& qst,
            const amrex::Real& bl_height,
            const amrex::Real& th,
            const amrex::Real& thv,
            const amrex::Real& qv = amrex::Real(0))
{
    amrex::Real hfx = -ust*tst;
    if (hfx <= 0 || !pblh_is_valid(bl_height)) {
        return amrex::Real(0);
    }
    if (qv > 0) {
        hfx = hfx*(one + virtual_temp_coef*qv) + virtual_temp_coef*th*(-ust*qst);
    }
    return std::cbrt(GRAVITY_ACCEL / thv * bl_height * hfx);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
calc_conv_vel (const amrex::Real& hfx,
            const amrex::Real& bl_height,
            const amrex::Real& thv)
{
    if (hfx <= 0 || !pblh_is_valid(bl_height)) {
        return amrex::Real(0);
    } else {
        return std::cbrt(GRAVITY_ACCEL / thv * bl_height * hfx);
    }
}
#endif
