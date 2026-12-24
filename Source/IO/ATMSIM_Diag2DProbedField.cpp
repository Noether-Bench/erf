#include "ATMSIM_Diag2DProbedField.H"

#include <unordered_set>

namespace plotfile_slab
{

namespace
{

const amrex::Vector<ProbedFieldDescriptor>& static_field_table ()
{
    static const amrex::Vector<ProbedFieldDescriptor> catalog{
        {ProbedFieldID::Rho,       "rho",       "Density sampled at the target level",                  "kg/m^3"},
        {ProbedFieldID::PotTemp,     "pottemp",     "ThetaValued temperature sampled at the target level",    "K"},
        {ProbedFieldID::Temp,      "temp",      "Temperature sampled at the target level",              "K"},
        {ProbedFieldID::Pressure,  "pressure",  "Pressure sampled at the target level",                 "Pa"},
        {ProbedFieldID::HeightAboveSeaLevel, "height_msl","Height above mean sea level sampled at the target level","m"},
        {ProbedFieldID::HeightAboveGround, "altitude_above_ground","Height above ground level sampled at the target level", "m"},
        {ProbedFieldID::Qv,        "qv",        "Water vap_transfer mixing ratio sampled at the target level", "kg/kg"},
        {ProbedFieldID::Qc,        "qc",        "CondenseVapor liquid_distribution water mixing ratio sampled at the target level", "kg/kg"},
        {ProbedFieldID::Qi,        "qi",        "CondenseVapor ice mixing ratio sampled at the target level",    "kg/kg"},
        {ProbedFieldID::Qr,        "qr",        "Hydrometeor mixing ratio sampled at the target level",         "kg/kg"},
        {ProbedFieldID::Qs,        "qs",        "Flake mixing ratio sampled at the target level",         "kg/kg"},
        {ProbedFieldID::Qg,        "qg",        "Rimed mixing ratio sampled at the target level",      "kg/kg"},
        {ProbedFieldID::TerrainImmersedMask, "terrain_IB_mask", "Immersed solid fraction at the nearest cell center", "1"},
        {ProbedFieldID::IbEbalNFaces,   "ibebal_nfaces", "IBSEB wall face count at the nearest cell center", "1"},
        {ProbedFieldID::IbEbalTSkin,    "ibebal_tskin", "Mean IBSEB wall skin_surf temperature at the nearest cell center", "K"},
        {ProbedFieldID::IbEbalH,        "ibebal_H", "Mean IBSEB wall sensible heat flux at the nearest cell center", "W/m^2"},
        {ProbedFieldID::WindEast,     "east_wind",    "Eastward wind sampled at the target level",             "m/s"},
        {ProbedFieldID::WindNorth,    "north_wind",   "Northward wind sampled at the target level",            "m/s"},
        {ProbedFieldID::W,         "w",         "Vertical wind sampled at the target level",             "m/s"},
        {ProbedFieldID::WindMagnitude,  "wind_speed_mf","Horizontal wind speed sampled at the target level",     "m/s"},
        {ProbedFieldID::WindBearing,    "wind_bearing_mf",  "Meteorological wind direction sampled at the target level", "degrees"},
    };

    return catalog;
}

bool field_usable_here (ProbedFieldID field_key, const SolverSettings& solver_config) noexcept
{
    const auto& mi = solver_config.humid_indices;
    switch (field_key) {
    case ProbedFieldID::Rho:
    case ProbedFieldID::PotTemp:
    case ProbedFieldID::Temp:
    case ProbedFieldID::Pressure:
    case ProbedFieldID::HeightAboveSeaLevel:
    case ProbedFieldID::HeightAboveGround:
        return true;
    case ProbedFieldID::Qv:
        return mi.qv >= 0;
    case ProbedFieldID::Qc:
        return mi.qc >= 0;
    case ProbedFieldID::Qi:
        return mi.qi >= 0;
    case ProbedFieldID::Qr:
        return mi.qr >= 0;
    case ProbedFieldID::Qs:
        return mi.qs >= 0;
    case ProbedFieldID::Qg:
        return mi.qg >= 0;
    case ProbedFieldID::TerrainImmersedMask:
    case ProbedFieldID::IbEbalNFaces:
    case ProbedFieldID::IbEbalTSkin:
    case ProbedFieldID::IbEbalH:
        return true;
    case ProbedFieldID::WindEast:
    case ProbedFieldID::WindNorth:
    case ProbedFieldID::W:
    case ProbedFieldID::WindMagnitude:
    case ProbedFieldID::WindBearing:
        return true;
    }

    return false;
}

}

const amrex::Vector<ProbedFieldDescriptor>&
probed_field_catalog ()
{
    return static_field_table();
}

const ProbedFieldDescriptor*
lookup_field_spec (const std::string& name)
{
    for (const auto& descriptor : probed_field_catalog()) {
        if (name == descriptor.name) {
            return &descriptor;
        }
    }

    return nullptr;
}

amrex::Vector<std::string>
list_available_probed_fields (const SolverSettings& solver_config)
{
    amrex::Vector<std::string> names;
    names.reserve(probed_field_catalog().size());

    for (const auto& descriptor : probed_field_catalog()) {
        if (field_usable_here(descriptor.id, solver_config)) {
            names.push_back(descriptor.name);
        }
    }

    return names;
}

ProbedFieldChoice
pick_probed_fields (const amrex::Vector<std::string>& requested,
                                 const SolverSettings& solver_config)
{
    ProbedFieldChoice selection;

    std::unordered_set<std::string> seen;

    for (const auto& name : requested) {
        const auto* descriptor = lookup_field_spec(name);
        if (descriptor == nullptr) {
            selection.unavailable.push_back(name);
            continue;
        }

        if (!field_usable_here(descriptor->id, solver_config)) {
            selection.unavailable.push_back(name);
            continue;
        }

        if (seen.insert(name).second) {
            selection.accepted.push_back(*descriptor);
        }
    }

    return selection;
}

std::string
probed_field_id_text (ProbedFieldID field_key)
{
    return probed_field_key(field_key);
}

}
