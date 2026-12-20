#include "ATMSIM_ShocEnergyBalancer.H"

using namespace amrex;

int
ShocEnergyBalancer::find_turb_top_level (const Vector<Real>& tke)
{
    int active_top_level = -1;
    for (int k = static_cast<int>(tke.size()) - 1; k >= 0; --k) {
        if (tke[k] > sgs_pbl::constants::tke_activity_cutoff()) {
            active_top_level = k;
            break;
        }
    }
    return active_top_level;
}

void
ShocEnergyBalancer::adjust_column (const ShocColumnFields& col,
                               int ic,
                               double dt,
                               const Vector<Real>& theta_liq_old,
                               const Vector<Real>& vap_prev_val,
                               const Vector<Real>& qc_before,
                               const Vector<Real>& ice_old,
                               const Vector<Real>& wind_u_old,
                               const Vector<Real>& wind_v_old,
                               const Vector<Real>& turb_energy_old,
                               Vector<Real>& theta_liq_new,
                               const Vector<Real>& vapor_new,
                               const Vector<Real>& liq_new,
                               const Vector<Real>& ice_new,
                               const Vector<Real>& velocity_iterate,
                               const Vector<Real>& wind_v_new,
                               const Vector<Real>& turb_energy_new)
{
    ShocColumnFields tmp;
    define_closure_column_data(tmp, col.layout, amrex::The_Cpu_Arena(), sgs_pbl::InitLocation::Host);

    auto rho = tmp.rho.array();
    auto dz = tmp.dz.array();
    auto zt = tmp.zt.array();
    auto pressure_ratio_pow = tmp.pressure_ratio_pow.array();
    auto surf_sensible_flux = tmp.surf_sensible_flux.array();
    auto surf_latent_flux = tmp.surf_latent_flux.array();
    auto theta_liq_base = tmp.theta_liq_base.array();
    auto vapor_base = tmp.vapor_base.array();
    auto liq_base = tmp.liq_base.array();
    auto ice_base = tmp.ice_base.array();
    auto wind_u_base = tmp.wind_u_base.array();
    auto wind_v_base = tmp.wind_v_base.array();
    auto turb_energy_base = tmp.tke_reference_fab.array();
    auto liq_pot_temp = tmp.liq_pot_temp.array();
    auto qw = tmp.qw.array();
    auto u = tmp.u.array();
    auto v = tmp.v.array();
    auto tke = tmp.tke.array();
    auto shoc_condensate = tmp.shoc_condensate.array();

    const auto inflow_density = col.rho.const_array();
    const auto dz_input = col.dz.const_array();
    const auto zt_input = col.zt.const_array();
    const auto exner_input = col.pressure_ratio_pow.const_array();
    const auto surf_sens_input = col.surf_sensible_flux.const_array();
    const auto surf_lat_input = col.surf_latent_flux.const_array();

    for (int k = 0; k < col.layout.nlev; ++k) {
        rho(ic,k,0) = inflow_density(ic,k,0);
        dz(ic,k,0) = dz_input(ic,k,0);
        zt(ic,k,0) = zt_input(ic,k,0);
        pressure_ratio_pow(ic,k,0) = exner_input(ic,k,0);
        theta_liq_base(ic,k,0) = theta_liq_old[k];
        vapor_base(ic,k,0) = vap_prev_val[k];
        liq_base(ic,k,0) = qc_before[k];
        ice_base(ic,k,0) = ice_old[k];
        wind_u_base(ic,k,0) = wind_u_old[k];
        wind_v_base(ic,k,0) = wind_v_old[k];
        turb_energy_base(ic,k,0) = turb_energy_old[k];
        liq_pot_temp(ic,k,0) = theta_liq_new[k];
        qw(ic,k,0) = vapor_new[k] + liq_new[k] + ice_new[k];
        u(ic,k,0) = velocity_iterate[k];
        v(ic,k,0) = wind_v_new[k];
        tke(ic,k,0) = turb_energy_new[k];
        shoc_condensate(ic,k,0) = liq_new[k] + ice_new[k];
    }

    surf_sensible_flux(ic,0,0) = surf_sens_input(ic,0,0);
    surf_latent_flux(ic,0,0) = surf_lat_input(ic,0,0);

    sgs_pbl::enforce_column_energy(sgs_pbl::make_energy_balancer_view(tmp, true), ic, dt);

    const auto liquid_theta_out = tmp.liq_pot_temp.const_array();
    for (int k = 0; k < col.layout.nlev; ++k) {
        theta_liq_new[k] = liquid_theta_out(ic,k,0);
    }
}
