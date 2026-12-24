#ifndef ATMSIM_SBM_STAGE_OWNERSHIP_H_
#define ATMSIM_SBM_STAGE_OWNERSHIP_H_

#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>

namespace atmsim_sbm {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
carry_host_slow_value (const amrex::Array4<amrex::Real>& current,
                          const amrex::Array4<const amrex::Real>& predictor,
                          const int i,
                          const int j,
                          const int k,
                          const int component,
                          const bool sbm_engaged,
                          const int cloud_state_index,
                          const int rain_state_index) noexcept
{
    const bool is_liquid_projected =
        sbm_engaged &&
        (component == cloud_state_index || component == rain_state_index);
    if (!is_liquid_projected) {
        current(i, j, k, component) = predictor(i, j, k, component);
    }
}

}

#endif
