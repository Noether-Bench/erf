#ifndef ATMSIM_LEAF_EXCHANGE_H_
#define ATMSIM_LEAF_EXCHANGE_H_

#include <cmath>

#include <AMReX_MultiFab.H>

#include <AtmSim_Constants.H>
#include <AtmSim_StateData.H>
#include <AtmSim_IndexMap.H>

AMREX_INLINE void
AddLeafExchangeSources (amrex::MultiFab&       cell_increment_mf,
                                const amrex::MultiFab& S_data,
                                const amrex::MultiFab& xvel,
                                const amrex::MultiFab& yvel,
                                const amrex::MultiFab& zvel,
                                const amrex::MultiFab* leaf_area_field,
                                const amrex::MultiFab& background_state,
                                const SolverSettings&    solver_config)
{
    BL_PROFILE("AddLeafExchangeSources");

    if (leaf_area_field == nullptr || !solver_config.canopy_biophysics_heat) {
        return;
    }

    const bool vapor_on = solver_config.moist_physics_kind != MoistureScheme::None;
    const amrex::Real foliage_theta = solver_config.canopy_leaf_theta_fixed;

    constexpr amrex::Real foliage_dim = amrex::Real(0.05);
    constexpr amrex::Real wind_clamp_min = amrex::Real(0.01);
    constexpr amrex::Real bl_resistance_coeff = amrex::Real(100.0);
    constexpr amrex::Real stomata_cond_floor = amrex::Real(0.01);
    constexpr amrex::Real molar_gas_const = amrex::Real(8.314);

    const amrex::Real zero_dev   = zero;
    const amrex::Real one_dev    = one;
    const amrex::Real two_dev    = two;
    const amrex::Real half_dev = half_value;
    const amrex::Real spec_heat_dev     = dry_spheat;
    const amrex::Real rd_rv_ratio_dev = dry_over_vapor_r;
    const amrex::Real latent_heat_dev     = L_v;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(cell_increment_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& box = mfi.tilebox();

        const auto& source = cell_increment_mf.array(mfi);
        const auto& state = S_data.const_array(mfi);
        const auto& u = xvel.const_array(mfi);
        const auto& v = yvel.const_array(mfi);
        const auto& w = zvel.const_array(mfi);
        const auto& frontal_density_arr = leaf_area_field->const_array(mfi);
        const auto& base = background_state.const_array(mfi);

        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real lad = frontal_density_arr(i, j, k);
            if (lad <= zero_dev) {
                return;
            }

            const amrex::Real rho = state(i, j, k, ConsDensity_comp);
            const amrex::Real theta_ambient = state(i, j, k, RhoPotTemp_comp) / rho;
            const amrex::Real pressure_ratio_pow = base(i, j, k, ReferenceProfile::ref_exner_comp);
            const amrex::Real pressure = base(i, j, k, ReferenceProfile::pbase_comp);
            const amrex::Real air_temp_val = theta_ambient * pressure_ratio_pow;
            const amrex::Real foliage_temp = foliage_theta * pressure_ratio_pow;

            const amrex::Real x_vel_cc = half_dev * (u(i, j, k) + u(i+1, j, k));
            const amrex::Real y_vel_cc = half_dev * (v(i, j, k) + v(i, j+1, k));
            const amrex::Real z_vel_cc = half_dev * (w(i, j, k) + w(i, j, k+1));
            const amrex::Real wind = std::sqrt(x_vel_cc*x_vel_cc + y_vel_cc*y_vel_cc + z_vel_cc*z_vel_cc);
            const amrex::Real bl_resistance =
                bl_resistance_coeff * std::sqrt(foliage_dim / amrex::max(wind, wind_clamp_min));

            const amrex::Real leaf_sensible_flux =
                two_dev * rho * spec_heat_dev * (foliage_temp - air_temp_val) / bl_resistance;
            source(i, j, k, RhoPotTemp_comp) +=
                leaf_sensible_flux * lad / (spec_heat_dev * pressure_ratio_pow);

            if (vapor_on) {
                const amrex::Real qv = state(i, j, k, RhoMoist1_comp) / rho;
                const amrex::Real temp_degc = foliage_temp - amrex::Real(273.15);
                const amrex::Real esat_leaf_pa =
                    amrex::Real(611.2) * std::exp(amrex::Real(17.67) * temp_degc /
                                                  (temp_degc + amrex::Real(243.5)));
                const amrex::Real qv_leaf_sat =
                    rd_rv_ratio_dev * esat_leaf_pa /
                    amrex::max(pressure - (one_dev - rd_rv_ratio_dev) * esat_leaf_pa, one_dev);
                const amrex::Real stomata_resist =
                    pressure /
                    amrex::max(stomata_cond_floor * molar_gas_const * air_temp_val,
                               amrex::Real(1.0e-20));
                const amrex::Real leaf_evap_flux =
                    rho * latent_heat_dev * amrex::max(qv_leaf_sat - qv, zero_dev) /
                    (amrex::Real(1.075) * bl_resistance + stomata_resist);

                source(i, j, k, RhoMoist1_comp) += leaf_evap_flux * lad / latent_heat_dev;
            }
        });
    }
}

#endif
