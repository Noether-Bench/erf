#ifndef ATMSIM_SBM_OWNERSHIP_H_
#define ATMSIM_SBM_OWNERSHIP_H_

#include "AtmSim_IndexMap.H"

#include <string>

namespace atmsim_sbm {

enum class StateWriteOrigin {
    Advection,
    Diffusion,
    Source,
    NonNegClamp,
    Microphysics,
    Wall,
    Boundary
};

[[nodiscard]] const char* state_write_origin_name (StateWriteOrigin path) noexcept;

[[nodiscard]] bool state_write_allowed (bool sbm_engaged, int component) noexcept;

[[nodiscard]] bool state_write_range_allowed (bool sbm_engaged, int first_component,
                                             int num_components) noexcept;

void require_state_write_allowed (bool sbm_engaged, int component, StateWriteOrigin path);

void require_state_write_range_allowed (bool sbm_engaged, int first_component,
                                       int num_components, StateWriteOrigin path);

}

#endif
