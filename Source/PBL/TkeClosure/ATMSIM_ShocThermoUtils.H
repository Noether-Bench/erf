#ifndef ATMSIM_SHOC_THERMO_UTILS_H_
#define ATMSIM_SHOC_THERMO_UTILS_H_

#include "AtmSim_Constants.H"
#include "AtmSim_ClosureConstants.H"
#include "ATMSIM_ShocTypes.H"

namespace sgs_pbl {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
sublimation_heat () noexcept
{
    return L_v + constants::latent_heat_fusion();
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
condensate_heat_release (amrex::Real qc,
                        amrex::Real qi) noexcept
{
    return L_v * amrex::max(amrex::Real(0.0), qc)
         + sublimation_heat() * amrex::max(amrex::Real(0.0), qi);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
theta_from_liquid_pot (amrex::Real liq_pot_temp,
                   amrex::Real qc,
                   amrex::Real qi,
                   amrex::Real pressure_ratio_pow) noexcept
{
    return liq_pot_temp
         + condensate_heat_release(qc, qi)
           / (dry_spheat * amrex::max(pressure_ratio_pow, amrex::Real(1.0e-12)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
temp_from_theta_liq (amrex::Real liq_pot_temp,
                         amrex::Real qc,
                         amrex::Real qi,
                         amrex::Real pressure_ratio_pow) noexcept
{
    return amrex::max(constants::temperature_floor(),
                      liq_pot_temp * amrex::max(pressure_ratio_pow, amrex::Real(1.0e-12))
                      + condensate_heat_release(qc, qi) / dry_spheat);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
liquid_potential_temp (amrex::Real pottemp,
                   amrex::Real qc,
                   amrex::Real qi,
                   amrex::Real pressure_ratio_pow) noexcept
{
    return pottemp
         - condensate_heat_release(qc, qi)
           / (dry_spheat * amrex::max(pressure_ratio_pow, amrex::Real(1.0e-12)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
moist_total_energy (amrex::Real tabs,
              amrex::Real z,
              amrex::Real qv,
              amrex::Real qc,
              amrex::Real qi,
              amrex::Real u,
              amrex::Real v,
              amrex::Real tke) noexcept
{
    amrex::ignore_unused(qi);
    return dry_spheat * tabs
         + GRAVITY_ACCEL * z
         + amrex::Real(0.5) * (u * u + v * v)
         + tke
         + sublimation_heat() * qv
         + constants::latent_heat_fusion() * amrex::max(amrex::Real(0.0), qc);
}

struct SubgridThermoState {
    amrex::Real tabs;
    amrex::Real qv;
    amrex::Real qc;
    amrex::Real qi;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
SubgridThermoState
state_from_subgrid_pdf (amrex::Real liq_pot_temp,
                       amrex::Real qw,
                       amrex::Real pressure_ratio_pow,
                       amrex::Real ice_seed,
                       amrex::Real pdf_liq) noexcept
{
    const amrex::Real ice_total = clamp_range(ice_seed, amrex::Real(0.0), amrex::max(amrex::Real(0.0), qw));
    const amrex::Real total_condensate = clamp_range(pdf_liq, amrex::Real(0.0), amrex::max(amrex::Real(0.0), qw - ice_total));

    SubgridThermoState st;
    st.qc = total_condensate;
    st.qi = ice_total;
    st.tabs = temp_from_theta_liq(liq_pot_temp, st.qc, st.qi, pressure_ratio_pow);
    st.qv = amrex::max(amrex::Real(0.0), qw - st.qc - st.qi);
    return st;
}

}

#endif
