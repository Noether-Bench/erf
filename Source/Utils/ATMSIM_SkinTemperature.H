#ifndef ATMSIM_SURFACE_TEMPERATURE_H_
#define ATMSIM_SURFACE_TEMPERATURE_H_

#include <iomanip>
#include <sstream>

#include <AMReX_Math.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <AtmSim_Constants.H>
#include <ATMSIM_STATE_LAW.H>

namespace atmsim_surface_temperature {

enum struct PressureDiagCode : int {
    none = 0,
    density_unusable,
    rho_theta_unusable,
    no_vapor_slot,
    rho_qv_unusable,
    qv_unusable,
    delta_z_unusable,
    invalid_pressure
};

struct PressureDiagResult {
    amrex::Real pressure = amrex::Real(0.0);
    amrex::Real qv = amrex::Real(0.0);
    PressureDiagCode error = PressureDiagCode::none;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PressureDiagResult
infer_surface_pressure (const amrex::Real rho,
                           const amrex::Real dens_potential,
                           const amrex::Real dens_vapor,
                           const bool moisture_flag,
                           const bool vapor_in_state,
                           const amrex::Real delta_z)
{
    PressureDiagResult result{};
    if (!amrex::Math::isfinite(rho) || rho <= amrex::Real(0.0)) {
        result.error = PressureDiagCode::density_unusable;
        return result;
    }
    if (!amrex::Math::isfinite(dens_potential) || dens_potential <= amrex::Real(0.0)) {
        result.error = PressureDiagCode::rho_theta_unusable;
        return result;
    }
    if (!amrex::Math::isfinite(delta_z)) {
        result.error = PressureDiagCode::delta_z_unusable;
        return result;
    }
    if (moisture_flag) {
        if (!vapor_in_state) {
            result.error = PressureDiagCode::no_vapor_slot;
            return result;
        }
        if (!amrex::Math::isfinite(dens_vapor)) {
            result.error = PressureDiagCode::rho_qv_unusable;
            return result;
        }
        result.qv = dens_vapor / rho;
        if (!amrex::Math::isfinite(result.qv)) {
            result.error = PressureDiagCode::qv_unusable;
            return result;
        }
        result.qv = amrex::max(result.qv, amrex::Real(0.0));
    }
    result.pressure = getPressureFromRhoTheta(dens_potential, result.qv) +
                      rho * GRAVITY_ACCEL * delta_z;
    if (!amrex::Math::isfinite(result.pressure) ||
        result.pressure <= amrex::Real(0.0)) {
        result.error = PressureDiagCode::invalid_pressure;
    }
    return result;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
face_pressure_from_cell (const amrex::Real rho,
                                const amrex::Real dens_potential,
                                const amrex::Real qv,
                                const amrex::Real delta_z)
{
    return getPressureFromRhoTheta(dens_potential, qv) + rho * GRAVITY_ACCEL * delta_z;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
estimate_surface_pressure (const amrex::Real rho,
                     const amrex::Real dens_potential,
                     const amrex::Real qv,
                     const amrex::Real delta_z)
{
    return face_pressure_from_cell(rho, dens_potential, qv, delta_z);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
usable_pressure (const amrex::Real pressure)
{
    return amrex::Math::isfinite(pressure) && pressure > amrex::Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
usable_temperature (const amrex::Real temperature)
{
    return amrex::Math::isfinite(temperature) && temperature > amrex::Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
potential_to_temperature (const amrex::Real pottemp,
                      const amrex::Real pressure,
                      const amrex::Real rdOverCp,
                      amrex::Real& temperature)
{
    if (!usable_pressure(pressure) || !usable_temperature(pottemp) ||
        !amrex::Math::isfinite(rdOverCp) || rdOverCp <= amrex::Real(0.0)) {
        return false;
    }
    const amrex::Real result = getTempFromPressureTheta(pressure, pottemp, rdOverCp);
    if (!usable_temperature(result)) {
        return false;
    }
    temperature = result;
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
temperature_to_potential (const amrex::Real temperature,
                      const amrex::Real pressure,
                      const amrex::Real rdOverCp,
                      amrex::Real& pottemp)
{
    if (!usable_pressure(pressure) || !usable_temperature(temperature) ||
        !amrex::Math::isfinite(rdOverCp) || rdOverCp <= amrex::Real(0.0)) {
        return false;
    }
    const amrex::Real result = getThetaFromTempPressure(temperature, pressure, rdOverCp);
    if (!usable_temperature(result)) {
        return false;
    }
    pottemp = result;
    return true;
}

enum struct SkinTempOrigin : int {
    tsk,
    sst,
    prescribed
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
sea_is_ignored (const bool ignore_sea_temp_requested, const bool have_skin_temp)
{
    return ignore_sea_temp_requested || have_skin_temp;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SkinTempOrigin
pick_temp_source (const bool on_land, const bool have_skin_temp, const bool drop_sst)
{
    if (have_skin_temp && (on_land || drop_sst)) {
        return SkinTempOrigin::tsk;
    }
    if (!on_land) {
        return SkinTempOrigin::sst;
    }
    return SkinTempOrigin::prescribed;
}

enum struct ConvertFaultCode : int {
    none = 0,
    density_unusable,
    rho_theta_unusable,
    no_vapor_slot,
    rho_qv_unusable,
    qv_unusable,
    delta_z_unusable,
    bad_potential_to_temperature,
    bad_temperature_to_potential,
    invalid_pressure,
    bad_skin_kelvin,
    bad_air_mixr,
    bad_surf_mixr
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
ConvertFaultCode
pressure_to_failure (const PressureDiagCode error)
{
    switch (error) {
    case PressureDiagCode::density_unusable:       return ConvertFaultCode::density_unusable;
    case PressureDiagCode::rho_theta_unusable:     return ConvertFaultCode::rho_theta_unusable;
    case PressureDiagCode::no_vapor_slot:  return ConvertFaultCode::no_vapor_slot;
    case PressureDiagCode::rho_qv_unusable:        return ConvertFaultCode::rho_qv_unusable;
    case PressureDiagCode::qv_unusable:            return ConvertFaultCode::qv_unusable;
    case PressureDiagCode::delta_z_unusable:       return ConvertFaultCode::delta_z_unusable;
    case PressureDiagCode::invalid_pressure:      return ConvertFaultCode::invalid_pressure;
    default:                                      return ConvertFaultCode::none;
    }
}

struct ConvertFaultRecord
{
    int code       = static_cast<int>(ConvertFaultCode::none);
    int count      = 0;
    int ghost_fault_count = 0;
    int bypass_qsat  = 0;
    int i = 0, j = 0, k = 0;
    amrex::Real rho       = amrex::Real(0.0);
    amrex::Real dens_potential = amrex::Real(0.0);
    amrex::Real dens_vapor    = amrex::Real(0.0);
    amrex::Real temp_surf    = amrex::Real(0.0);
    amrex::Real pressure  = amrex::Real(0.0);
    amrex::Real delta_z   = amrex::Real(0.0);
    amrex::Real air_mixr     = amrex::Real(0.0);
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void
log_conversion_failure (ConvertFaultRecord* fail,
                           const bool fatal,
                           const ConvertFaultCode code,
                           const int i, const int j, const int k,
                           const amrex::Real rho       = amrex::Real(0.0),
                           const amrex::Real dens_potential = amrex::Real(0.0),
                           const amrex::Real dens_vapor    = amrex::Real(0.0),
                           const amrex::Real temp_surf    = amrex::Real(0.0),
                           const amrex::Real pressure  = amrex::Real(0.0),
                           const amrex::Real delta_z   = amrex::Real(0.0),
                           const amrex::Real air_mixr     = amrex::Real(0.0))
{
    if (!fatal) {
        amrex::Gpu::Atomic::Add(&fail->ghost_fault_count, 1);
        return;
    }

    amrex::Gpu::Atomic::Add(&fail->count, 1);

    constexpr int unset_code = static_cast<int>(ConvertFaultCode::none);
    if (amrex::Gpu::Atomic::CAS(&fail->code, unset_code, static_cast<int>(code)) != unset_code) {
        return;
    }

    fail->i = i; fail->j = j; fail->k = k;
    fail->rho       = rho;
    fail->dens_potential = dens_potential;
    fail->dens_vapor    = dens_vapor;
    fail->temp_surf    = temp_surf;
    fail->pressure  = pressure;
    fail->delta_z   = delta_z;
    fail->air_mixr     = air_mixr;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
PressureDiagResult
infer_and_log_surface_pressure (ConvertFaultRecord* fail,
                                      const bool fatal,
                                      const int i, const int j, const int k,
                                      const amrex::Real rho,
                                      const amrex::Real dens_potential,
                                      const amrex::Real dens_vapor,
                                      const bool moisture_flag,
                                      const bool vapor_in_state,
                                      const amrex::Real delta_z,
                                      const amrex::Real sfc_temp_val = amrex::Real(0.0))
{
    const auto result = infer_surface_pressure(rho, dens_potential, dens_vapor, moisture_flag,
                                                   vapor_in_state, delta_z);
    if (result.error != PressureDiagCode::none) {
        log_conversion_failure(fail, fatal, pressure_to_failure(result.error),
                                  i, j, k, rho, dens_potential, dens_vapor,
                                  sfc_temp_val, result.pressure, delta_z);
    }
    return result;
}

AMREX_FORCE_INLINE
const char*
convert_fault_text (const ConvertFaultCode code)
{
    switch (code) {
    case ConvertFaultCode::density_unusable:
        return "the density of the state cell is not usable";
    case ConvertFaultCode::rho_theta_unusable:
        return "the (rho pottemp) of the state cell is not usable";
    case ConvertFaultCode::no_vapor_slot:
        return "the state carries no water vap_transfer component to convert";
    case ConvertFaultCode::rho_qv_unusable:
        return "the (rho qv) of the state cell is not usable";
    case ConvertFaultCode::qv_unusable:
        return "the water vap_transfer mixing ratio derived from the state cell is not usable";
    case ConvertFaultCode::delta_z_unusable:
        return "the geometry-derived boundary-to-cell height difference is not finite";
    case ConvertFaultCode::bad_potential_to_temperature:
        return "the surface potential temperature could not be converted to absolute temperature";
    case ConvertFaultCode::bad_temperature_to_potential:
        return "the surface temperature could not be converted to potential temperature";
    case ConvertFaultCode::invalid_pressure:
        return "the surface pressure derived from the state cell is not usable";
    case ConvertFaultCode::bad_skin_kelvin:
        return "the skin_surf temperature is not usable";
    case ConvertFaultCode::bad_air_mixr:
        return "the reference-height water vap_transfer mixing ratio is not usable";
    case ConvertFaultCode::bad_surf_mixr:
        return "the surface mixing ratio came out non-finite";
    default:
        return "the conversion failed for a reason that was not recorded";
    }
}

inline void
halt_on_conversion_fault (const char* who,
                             const int lev,
                             ConvertFaultRecord const& fail)
{
    int failed_on_any_rank = (fail.code != static_cast<int>(ConvertFaultCode::none)) ? 1 : 0;
    amrex::ParallelDescriptor::ReduceIntMax(failed_on_any_rank);
    if (failed_on_any_rank == 0) { return; }

    if (fail.code != static_cast<int>(ConvertFaultCode::none)) {
        const auto code = static_cast<ConvertFaultCode>(fail.code);

        const bool is_convert_fault = (code == ConvertFaultCode::bad_potential_to_temperature ||
                                    code == ConvertFaultCode::bad_temperature_to_potential);
        const bool carries_state = (code != ConvertFaultCode::no_vapor_slot);
        const bool carries_vapor = (is_convert_fault ||
                                code == ConvertFaultCode::rho_qv_unusable ||
                                code == ConvertFaultCode::qv_unusable     ||
                                code == ConvertFaultCode::bad_air_mixr  ||
                                code == ConvertFaultCode::bad_surf_mixr);
        const bool carries_surface = (is_convert_fault ||
                                  code == ConvertFaultCode::invalid_pressure ||
                                  code == ConvertFaultCode::delta_z_unusable ||
                                  code == ConvertFaultCode::bad_skin_kelvin ||
                                  code == ConvertFaultCode::bad_surf_mixr);
        const bool carries_q_air = (code == ConvertFaultCode::bad_air_mixr ||
                                code == ConvertFaultCode::bad_surf_mixr);

        std::ostringstream msg;
        msg << who << ": surface conversion failed at level " << lev
            << " [rank " << amrex::ParallelDescriptor::MyProc() << "]\n"
            << "  " << fail.count << " of the cells this fill owns failed";
        if (fail.ghost_fault_count > 0) {
            msg << " (and " << fail.ghost_fault_count << " halo cells, which are not fatal)";
        }
        msg << "\n  first failure at (" << fail.i << "," << fail.j << "," << fail.k << "): "
            << convert_fault_text(code) << "\n";

        if (carries_state) {
            msg << std::setprecision(10) << "    rho = " << fail.rho
                << "   (rho pottemp) = " << fail.dens_potential;
            if (carries_vapor)   { msg << "   (rho qv) = " << fail.dens_vapor; }
            if (carries_q_air)   { msg << "   air_mixr = " << fail.air_mixr; }
            if (carries_surface) {
                msg << "\n    surface temperature = " << fail.temp_surf
                    << "   pressure = " << fail.pressure
                    << "   delta_z = " << fail.delta_z;
            }
            msg << "\n";
        }

        amrex::AllPrint() << msg.str() << std::flush;
    }

    amrex::ParallelDescriptor::Barrier();
    amrex::Abort(std::string(who) + ": could not convert the surface state (see above)");
}

}

#endif
