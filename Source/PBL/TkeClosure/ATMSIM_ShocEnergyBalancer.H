#ifndef ATMSIM_SHOC_ENERGY_BALANCER_H_
#define ATMSIM_SHOC_ENERGY_BALANCER_H_

#include "AtmSim_ClosureColumnData.H"
#include "AtmSim_ClosureConstants.H"
#include "ATMSIM_ShocThermoUtils.H"

#include "AtmSim_Constants.H"

namespace sgs_pbl {

struct ShocEnergyBalancerView
{
    amrex::Array4<const amrex::Real> rho;
    amrex::Array4<const amrex::Real> dz;
    amrex::Array4<const amrex::Real> zt;
    amrex::Array4<const amrex::Real> pressure_ratio_pow;
    amrex::Array4<const amrex::Real> surf_sensible_flux;
    amrex::Array4<const amrex::Real> surf_latent_flux;

    amrex::Array4<const amrex::Real> theta_liq_base;
    amrex::Array4<const amrex::Real> vapor_base;
    amrex::Array4<const amrex::Real> liq_base;
    amrex::Array4<const amrex::Real> ice_base;
    amrex::Array4<const amrex::Real> wind_u_base;
    amrex::Array4<const amrex::Real> wind_v_base;
    amrex::Array4<const amrex::Real> turb_energy_base;

    amrex::Array4<amrex::Real> liq_pot_temp;
    amrex::Array4<const amrex::Real> qw;
    amrex::Array4<const amrex::Real> u;
    amrex::Array4<const amrex::Real> v;
    amrex::Array4<const amrex::Real> tke;
    amrex::Array4<const amrex::Real> shoc_condensate;

    int nlev = 0;
    bool with_momentum_energy = true;
};

inline ShocEnergyBalancerView
make_energy_balancer_view (ShocColumnFields& col,
                        bool with_momentum_energy)
{
    return {
        col.rho.const_array(),
        col.dz.const_array(),
        col.zt.const_array(),
        col.pressure_ratio_pow.const_array(),
        col.surf_sensible_flux.const_array(),
        col.surf_latent_flux.const_array(),
        col.theta_liq_base.const_array(),
        col.vapor_base.const_array(),
        col.liq_base.const_array(),
        col.ice_base.const_array(),
        col.wind_u_base.const_array(),
        col.wind_v_base.const_array(),
        col.tke_reference_fab.const_array(),
        col.liq_pot_temp.array(),
        col.qw.const_array(),
        col.u.const_array(),
        col.v.const_array(),
        col.tke.const_array(),
        col.shoc_condensate.const_array(),
        col.layout.nlev,
        with_momentum_energy
    };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int
find_turb_top_level (const amrex::Array4<const amrex::Real>& tke,
                     int ic,
                     int nlev) noexcept
{
    int active_top_level = -1;
    for (int k = nlev - 1; k >= 0; --k) {
        if (tke(ic,k,0) > constants::tke_activity_cutoff()) {
            active_top_level = k;
            break;
        }
    }
    return active_top_level;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void
enforce_column_energy (const ShocEnergyBalancerView& v,
                         int ic,
                         double implicit_timestep) noexcept
{
    amrex::Real dt = static_cast<amrex::Real>(implicit_timestep);

    const int active_top_level = find_turb_top_level(v.tke, ic, v.nlev);
    if (active_top_level < 0) {
        return;
    }

    amrex::Real energy_initial = amrex::Real(0.0);
    amrex::Real energy_final = amrex::Real(0.0);
    amrex::Real column_mass = amrex::Real(0.0);

    for (int k = 0; k <= active_top_level; ++k) {
        const amrex::Real mass = v.rho(ic,k,0) * v.dz(ic,k,0);
        const amrex::Real temperature_old = sgs_pbl::temp_from_theta_liq(v.theta_liq_base(ic,k,0),
                                                                    v.liq_base(ic,k,0),
                                                                    v.ice_base(ic,k,0),
                                                                    v.pressure_ratio_pow(ic,k,0));

        const sgs_pbl::SubgridThermoState updated =
            sgs_pbl::state_from_subgrid_pdf(v.liq_pot_temp(ic,k,0), v.qw(ic,k,0), v.pressure_ratio_pow(ic,k,0),
                                        v.ice_base(ic,k,0), v.shoc_condensate(ic,k,0));

        energy_initial += mass * moist_total_energy(temperature_old, v.zt(ic,k,0),
                                             v.vapor_base(ic,k,0), v.liq_base(ic,k,0), v.ice_base(ic,k,0),
                                             v.wind_u_base(ic,k,0), v.wind_v_base(ic,k,0), v.turb_energy_base(ic,k,0));
        const amrex::Real wind_u_final = v.with_momentum_energy
            ? v.u(ic,k,0) : v.wind_u_base(ic,k,0);
        const amrex::Real wind_v_final = v.with_momentum_energy
            ? v.v(ic,k,0) : v.wind_v_base(ic,k,0);
        energy_final += mass * moist_total_energy(updated.tabs, v.zt(ic,k,0),
                                            updated.qv, updated.qc, updated.qi,
                                            wind_u_final, wind_v_final, v.tke(ic,k,0));
        column_mass += mass;
    }

    if (column_mass <= amrex::Real(0.0)) {
        return;
    }

    const amrex::Real latent_flux_scale = L_v + constants::latent_heat_fusion();
    const amrex::Real energy_goal = energy_initial
        + dt * v.rho(ic,0,0)
        * (dry_spheat * v.pressure_ratio_pow(ic,0,0) * v.surf_sensible_flux(ic,0,0)
           + latent_flux_scale * v.surf_latent_flux(ic,0,0));
    const amrex::Real temp_increment = (energy_goal - energy_final) / (dry_spheat * column_mass);

    for (int k = 0; k <= active_top_level; ++k) {
        v.liq_pot_temp(ic,k,0) += temp_increment / amrex::max(v.pressure_ratio_pow(ic,k,0), amrex::Real(1.0e-12));
    }
}

}

class ShocEnergyBalancer
{
public:
    static int find_turb_top_level (const amrex::Vector<amrex::Real>& tke);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static int find_turb_top_level (const amrex::Array4<const amrex::Real>& tke,
                                    int ic,
                                    int nlev) noexcept
    {
        return sgs_pbl::find_turb_top_level(tke, ic, nlev);
    }

    static void adjust_column (const ShocColumnFields& col,
                              int ic,
                              double dt,
                              const amrex::Vector<amrex::Real>& theta_liq_old,
                              const amrex::Vector<amrex::Real>& vap_prev_val,
                              const amrex::Vector<amrex::Real>& qc_before,
                              const amrex::Vector<amrex::Real>& ice_old,
                              const amrex::Vector<amrex::Real>& wind_u_old,
                              const amrex::Vector<amrex::Real>& wind_v_old,
                              const amrex::Vector<amrex::Real>& turb_energy_old,
                              amrex::Vector<amrex::Real>& theta_liq_new,
                              const amrex::Vector<amrex::Real>& vapor_new,
                              const amrex::Vector<amrex::Real>& liq_new,
                              const amrex::Vector<amrex::Real>& ice_new,
                              const amrex::Vector<amrex::Real>& velocity_iterate,
                              const amrex::Vector<amrex::Real>& wind_v_new,
                              const amrex::Vector<amrex::Real>& turb_energy_new);
};

#endif
