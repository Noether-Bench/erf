#include "ATMSIM_BinMicroOwnership.H"

#include <AMReX.H>

#include <limits>

namespace atmsim_sbm {

const char* state_write_origin_name (const StateWriteOrigin path) noexcept
{
    switch (path) {
    case StateWriteOrigin::Advection: return "advection";
    case StateWriteOrigin::Diffusion: return "diffusion";
    case StateWriteOrigin::Source: return "source";
    case StateWriteOrigin::NonNegClamp: return "positivity";
    case StateWriteOrigin::Microphysics: return "microphysics";
    case StateWriteOrigin::Wall: return "wall";
    case StateWriteOrigin::Boundary: return "boundary";
    }
    return "unknown";
}

bool state_write_allowed (const bool sbm_engaged, const int component) noexcept
{
    return state_write_range_allowed(sbm_engaged, component, 1);
}

bool state_write_range_allowed (const bool sbm_engaged, const int first_component,
                               const int num_components) noexcept
{
    if (first_component < 0 || num_components <= 0 ||
        num_components > std::numeric_limits<int>::max() - first_component) {
        return false;
    }
    if (!sbm_engaged) return true;
    const int past_last_component = first_component + num_components;
    return !(first_component <= RhoMoist2_comp && RhoMoist2_comp < past_last_component) &&
           !(first_component <= RhoMoist3_comp && RhoMoist3_comp < past_last_component);
}

void require_state_write_allowed (const bool sbm_engaged, const int component,
                               const StateWriteOrigin path)
{
    require_state_write_range_allowed(sbm_engaged, component, 1, path);
}

void require_state_write_range_allowed (const bool sbm_engaged, const int first_component,
                                       const int num_components, const StateWriteOrigin path)
{
    if (!state_write_range_allowed(sbm_engaged, first_component, num_components)) {
        const std::string range = num_components > 0 && first_component >= 0 &&
            num_components <= std::numeric_limits<int>::max() - first_component
            ? " [" + std::to_string(first_component) + "," +
              std::to_string(first_component + num_components) + ")"
            : " (invalid range)";
        amrex::Abort(std::string("SBM owns compact qc/qr; native ") +
                     state_write_origin_name(path) + " write denied for component range" + range);
    }
}

}
