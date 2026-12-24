#ifndef ATMSIM_SUBGRID_TRANSPORT_STRUCT_H_
#define ATMSIM_SUBGRID_TRANSPORT_STRUCT_H_

#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cctype>
#include <string>

enum class SubgridTransportMode
{
    DirectUpdate
};

enum class SubgridMomentumMode
{
    None,
    DirectUpdate
};

inline const char*
subgrid_transport_mode_name (SubgridTransportMode mode)
{
    switch (mode) {
    case SubgridTransportMode::DirectUpdate: return "state_update";
    }
    return "unknown";
}

inline const char*
subgrid_momentum_mode_name (SubgridMomentumMode mode)
{
    switch (mode) {
    case SubgridMomentumMode::None:        return "none";
    case SubgridMomentumMode::DirectUpdate: return "state_update";
    }
    return "unknown";
}

inline bool
subgrid_momentum_is_state_update (SubgridMomentumMode mode)
{
    return (mode == SubgridMomentumMode::DirectUpdate);
}

inline bool
tke_disables_momentum_transport (SubgridMomentumMode mode)
{
    return (mode == SubgridMomentumMode::None);
}

inline std::string
subgrid_lowercase (std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
                   [] (unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

inline bool
parse_subgrid_transport_mode_string (std::string value,
                                  SubgridTransportMode& mode,
                                  std::string& error_message)
{
    value = subgrid_lowercase(value);
    if (value == "state_update") {
        mode = SubgridTransportMode::DirectUpdate;
        return true;
    }
    if (value == "host_diffusion") {
        error_message =
            "sim.sgs_pbl.subgrid_transport_mode = host_diffusion has been removed for native LEGACY_CLOSURE_PBL. Use sim.sgs_pbl.subgrid_transport_mode = state_update.";
        return false;
    }
    if (value == "want_tendencies") {
        error_message =
            "sim.sgs_pbl.subgrid_transport_mode = want_tendencies has been removed for native LEGACY_CLOSURE_PBL. Use sim.sgs_pbl.subgrid_transport_mode = state_update. Native LEGACY_CLOSURE_PBL now applies its coupled column increment before the dycore to avoid splitting pottemp and momentum from humidity_in.";
        return false;
    }

    error_message = "sim.sgs_pbl.subgrid_transport_mode must be 'state_update'";
    return false;
}

inline bool
parse_subgrid_momentum_mode_string (std::string value,
                                      SubgridMomentumMode& mode,
                                      std::string& error_message)
{
    value = subgrid_lowercase(value);
    if (value == "none") {
        mode = SubgridMomentumMode::None;
        return true;
    }
    if (value == "state_update") {
        mode = SubgridMomentumMode::DirectUpdate;
        return true;
    }
    if (value == "host_diffusion") {
        error_message =
            "sim.sgs_pbl.subgrid_momentum_mode = host_diffusion has been removed for native LEGACY_CLOSURE_PBL. Use 'state_update' to retain LEGACY_CLOSURE_PBL momentum transport, or 'none' to disable LEGACY_CLOSURE_PBL momentum transport.";
        return false;
    }

    error_message = "sim.sgs_pbl.subgrid_momentum_mode must be 'none' or 'state_update'";
    return false;
}

inline void
read_tke_transport_modes (SubgridTransportMode& subgrid_transport_mode,
                           SubgridMomentumMode& subgrid_momentum_mode)
{
    amrex::ParmParse pp("sim.sgs_pbl");

    std::string subgrid_transport_mode_string;
    if (pp.query("subgrid_transport_mode", subgrid_transport_mode_string)) {
        std::string error_message;
        if (!parse_subgrid_transport_mode_string(subgrid_transport_mode_string,
                                              subgrid_transport_mode,
                                              error_message)) {
            amrex::Abort(error_message.c_str());
        }
    }

    std::string subgrid_momentum_mode_string;
    if (pp.query("subgrid_momentum_mode", subgrid_momentum_mode_string)) {
        std::string error_message;
        if (!parse_subgrid_momentum_mode_string(subgrid_momentum_mode_string,
                                                  subgrid_momentum_mode,
                                                  error_message)) {
            amrex::Abort(error_message.c_str());
        }
    }
}
#endif
