#ifndef ATMSIM_DIAG2DPROBED_FIELD_H_
#define ATMSIM_DIAG2DPROBED_FIELD_H_

#include <string>

#include <AMReX_GpuQualifiers.H>
#include <AMReX_Vector.H>

#include "AtmSim_StateData.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_TerrainGeometry.H"


namespace plotfile_slab
{

enum class ProbedFieldID
{
    Rho,
    PotTemp,
    Temp,
    Pressure,
    HeightAboveSeaLevel,
    HeightAboveGround,
    Qv,
    Qc,
    Qi,
    Qr,
    Qs,
    Qg,
    TerrainImmersedMask,
    IbEbalNFaces,
    IbEbalTSkin,
    IbEbalH,
    WindEast,
    WindNorth,
    W,
    WindMagnitude,
    WindBearing
};

struct ProbedFieldDescriptor
{
    ProbedFieldID id;
    const char* name;
    const char* verbose_name;
    const char* units;
};

struct ProbedFieldChoice
{
    amrex::Vector<ProbedFieldDescriptor> accepted;
    amrex::Vector<std::string> unavailable;
};

const amrex::Vector<ProbedFieldDescriptor>& probed_field_catalog ();

const ProbedFieldDescriptor* lookup_field_spec (const std::string& name);

amrex::Vector<std::string> list_available_probed_fields (const SolverSettings& solver_config);

ProbedFieldChoice pick_probed_fields (const amrex::Vector<std::string>& requested,
                                                       const SolverSettings& solver_config);

std::string probed_field_id_text (ProbedFieldID field_key);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool probed_field_is_airflow (ProbedFieldID field_key) noexcept
{
    switch (field_key) {
    case ProbedFieldID::WindEast:
    case ProbedFieldID::WindNorth:
    case ProbedFieldID::W:
    case ProbedFieldID::WindMagnitude:
    case ProbedFieldID::WindBearing:
        return true;
    default:
        return false;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool probed_field_is_immersed (ProbedFieldID field_key) noexcept
{
    return field_key == ProbedFieldID::TerrainImmersedMask ||
           field_key == ProbedFieldID::IbEbalNFaces ||
           field_key == ProbedFieldID::IbEbalTSkin ||
           field_key == ProbedFieldID::IbEbalH;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool probed_field_is_scalar (ProbedFieldID field_key) noexcept
{
    return !probed_field_is_airflow(field_key);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real eval_field_at_cell (ProbedFieldID field_key,
                                 const amrex::Array4<const amrex::Real>& cell_state_arr,
                                 const amrex::Array4<const amrex::Real>& height_cc_arr,
                                 const amrex::Array4<const amrex::Real>& height_nd_arr,
                                 const amrex::Array4<const amrex::Real>& surface_height_nd_arr,
                                 const amrex::Array4<const amrex::Real>& hse_pressure_arr,
                                 bool have_cc_heights,
                                 bool hse_pressure_enabled,
                                 int i, int j, int k,
                                 const MoistureSlots& humid_indices) noexcept
{
    const amrex::Real rho = cell_state_arr(i, j, k, ConsDensity_comp);
    const bool vapor_on = (humid_indices.qv >= 0);
    const amrex::Real vapor_specific_humidity = vapor_on
        ? cell_state_arr(i, j, k, humid_indices.qv) / rho
        : amrex::Real(0.0);

    switch (field_key) {
    case ProbedFieldID::Rho:
        return rho;
    case ProbedFieldID::PotTemp:
        return cell_state_arr(i, j, k, RhoPotTemp_comp) / rho;
    case ProbedFieldID::Temp:
        return getTempFromRhoRhoTheta(rho, cell_state_arr(i, j, k, RhoPotTemp_comp), vapor_specific_humidity);
    case ProbedFieldID::Pressure:
        return hse_pressure_enabled ? hse_pressure_arr(i, j, k)
                                : getPressureFromRhoTheta(cell_state_arr(i, j, k, RhoPotTemp_comp), vapor_specific_humidity);
    case ProbedFieldID::HeightAboveSeaLevel:
        if (have_cc_heights) {
            return height_cc_arr(i, j, k);
        }
        return Evaluate_Height_AtCellCenter(i, j, k, height_nd_arr);
    case ProbedFieldID::HeightAboveGround:
        return Compute_AGL_AtCellCenter(i, j, k, surface_height_nd_arr, height_nd_arr);
    case ProbedFieldID::Qv:
        return vapor_on ? cell_state_arr(i, j, k, humid_indices.qv) / rho : amrex::Real(0.0);
    case ProbedFieldID::Qc:
        return (humid_indices.qc >= 0) ? cell_state_arr(i, j, k, humid_indices.qc) / rho : amrex::Real(0.0);
    case ProbedFieldID::Qi:
        return (humid_indices.qi >= 0) ? cell_state_arr(i, j, k, humid_indices.qi) / rho : amrex::Real(0.0);
    case ProbedFieldID::Qr:
        return (humid_indices.qr >= 0) ? cell_state_arr(i, j, k, humid_indices.qr) / rho : amrex::Real(0.0);
    case ProbedFieldID::Qs:
        return (humid_indices.qs >= 0) ? cell_state_arr(i, j, k, humid_indices.qs) / rho : amrex::Real(0.0);
    case ProbedFieldID::Qg:
        return (humid_indices.qg >= 0) ? cell_state_arr(i, j, k, humid_indices.qg) / rho : amrex::Real(0.0);
    case ProbedFieldID::TerrainImmersedMask:
    case ProbedFieldID::IbEbalNFaces:
    case ProbedFieldID::IbEbalTSkin:
    case ProbedFieldID::IbEbalH:
    case ProbedFieldID::WindEast:
    case ProbedFieldID::WindNorth:
    case ProbedFieldID::W:
    case ProbedFieldID::WindMagnitude:
    case ProbedFieldID::WindBearing:
        return amrex::Real(0.0);
    }

    return amrex::Real(0.0);
}

inline const char*
probed_field_key (ProbedFieldID field_key) noexcept
{
    switch (field_key) {
    case ProbedFieldID::Rho:       return "rho";
    case ProbedFieldID::PotTemp:     return "pottemp";
    case ProbedFieldID::Temp:      return "temp";
    case ProbedFieldID::Pressure:  return "pressure";
    case ProbedFieldID::HeightAboveSeaLevel: return "height_msl";
    case ProbedFieldID::HeightAboveGround: return "altitude_above_ground";
    case ProbedFieldID::Qv:        return "qv";
    case ProbedFieldID::Qc:        return "qc";
    case ProbedFieldID::Qi:        return "qi";
    case ProbedFieldID::Qr:        return "qr";
    case ProbedFieldID::Qs:        return "qs";
    case ProbedFieldID::Qg:        return "qg";
    case ProbedFieldID::TerrainImmersedMask: return "terrain_IB_mask";
    case ProbedFieldID::IbEbalNFaces:   return "ibebal_nfaces";
    case ProbedFieldID::IbEbalTSkin:    return "ibebal_tskin";
    case ProbedFieldID::IbEbalH:        return "ibebal_H";
    case ProbedFieldID::WindEast:     return "east_wind";
    case ProbedFieldID::WindNorth:    return "north_wind";
    case ProbedFieldID::W:         return "w";
    case ProbedFieldID::WindMagnitude: return "wind_speed_mf";
    case ProbedFieldID::WindBearing:    return "wind_bearing_mf";
    }

    return "unknown";
}

}

#endif
