#ifndef ATMSIM_DROP_COALESCENCE_KERNELS_H_
#define ATMSIM_DROP_COALESCENCE_KERNELS_H_

#include <algorithm>
#include "AtmSim_Constants.H"
#include "ATMSIM_DropPCDefinitions.H"


AMREX_ENUM(TempRhoFieldSlots,
    temperature,
    air_density,
    FIELD_COUNT
);

AMREX_ENUM(FullFieldSlots,
    temperature,
    pressure,
    air_density,
    qv,
    FIELD_COUNT
);

template<typename RT, int SPACEDIM>
struct DropPairKernels
{
    const RT gas_mean_free_path_ref = RT(6.62e-8);
    const RT knudsen_coeff_a = RT(2.51);
    const RT knudsen_coeff_b = RT(0.8);
    const RT knudsen_coeff_c = RT(0.55);
    const RT shape_coeff = RT(1.0);

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT additive_sum_kernel ( const RT a_radius_1,
                 const RT a_radius_2    ) const noexcept
    {
        RT b = RT(1.5e03);
        auto X_1 = RT(sphere_volume_factor) * a_radius_1*a_radius_1*a_radius_1;
        auto X_2 = RT(sphere_volume_factor) * a_radius_2*a_radius_2*a_radius_2;
        return b * (X_1 + X_2);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT pairSpeedMagnitude ( const RT* const a_velocity_1,
                       const RT* const a_velocity_2,
                       const RT* const a_position_1,
                       const RT* const a_position_2,
                       const CloudDropRelativeVelocityType a_velocity_kind ) const noexcept
    {
        RT dv = 0;
        if (a_velocity_kind == CloudDropRelativeVelocityType::radial_speed) {
            RT dr = 0, dv2 = 0;
            for (int d = 0; d < SPACEDIM; d++) {
                const RT ddv = a_velocity_1[d]-a_velocity_2[d];
                const RT ddx = a_position_1[d]-a_position_2[d];
                dv  += ddv*ddx;
                dr  += ddx*ddx;
                dv2 += ddv*ddv;
            }
            dv = (dr > RT(0)) ? std::abs(dv) / std::sqrt(dr) : std::sqrt(dv2);
        } else {
            for (int d = 0; d < SPACEDIM; d++) {
                dv += (a_velocity_1[d]-a_velocity_2[d])*(a_velocity_1[d]-a_velocity_2[d]);
            }
            dv = std::sqrt(dv);
        }
        return dv;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT gravity_collision_kernel (  const RT a_radius_1,
                        const RT a_radius_2,
                        const RT* const a_velocity_1,
                        const RT* const a_velocity_2,
                        const RT* const a_position_1,
                        const RT* const a_position_2,
                        const CloudDropRelativeVelocityType a_velocity_kind ) const noexcept
    {
        auto p = std::min(a_radius_1,a_radius_2) / std::max(a_radius_1,a_radius_2);
        auto E = RT(0.5)*p*p / ((RT(1.0)+p)*(RT(1.0)+p));

        const RT dv = pairSpeedMagnitude(a_velocity_1, a_velocity_2, a_position_1, a_position_2, a_velocity_kind);

        return PI*(a_radius_1+a_radius_2)*(a_radius_1+a_radius_2)*E*dv;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT geometric ( const RT a_radius_1,
                   const RT a_radius_2,
                   const RT* const a_velocity_1,
                   const RT* const a_velocity_2,
                   const RT* const a_position_1,
                   const RT* const a_position_2,
                   const CloudDropRelativeVelocityType a_velocity_kind ) const noexcept
    {
        return PI*(a_radius_1+a_radius_2)*(a_radius_1+a_radius_2)*pairSpeedMagnitude(a_velocity_1, a_velocity_2, a_position_1, a_position_2, a_velocity_kind);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT efficiency_collision_kernel ( const RT a_radius_1,
               const RT a_radius_2,
               const RT* const a_velocity_1,
               const RT* const a_velocity_2,
               const RT* const a_position_1,
               const RT* const a_position_2,
               const CloudDropRelativeVelocityType a_velocity_kind ) const noexcept
    {
        auto r1 = std::max( a_radius_1, a_radius_2 );
        auto r2 = std::min( a_radius_1, a_radius_2 );
        auto radius_sum = r1 + r2;

        RT pair_rate_factor = RT(1.0);
        if( r1 <= RT(5.E-5) ) {
            pair_rate_factor = RT(4.5E+8) * ( r1*r1 ) * ( RT(1.0) - RT(3.E-6)/(std::max(RT(3.01E-6),r1)) );
        }
        pair_rate_factor *= (PI*radius_sum*radius_sum);

        const RT dv = pairSpeedMagnitude(a_velocity_1, a_velocity_2, a_position_1, a_position_2, a_velocity_kind);

        return pair_rate_factor*dv;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT table_radius_bin (const int a_i  ) const noexcept
    {
        static const RT vec[15] = {  RT(6.0),
                                     RT(8.0),
                                    RT(10.0),
                                    RT(15.0),
                                    RT(20.0),
                                    RT(25.0),
                                    RT(30.0),
                                    RT(40.0),
                                    RT(50.0),
                                    RT(60.0),
                                    RT(70.0),
                                   RT(100.0),
                                   RT(150.0),
                                   RT(200.0),
                                   RT(300.0)};
        return vec[a_i];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int table_radius_bin ( const RT a_r  ) const noexcept
    {
        auto radius_micron = a_r*RT(1.0e6);
        int i;
        for (i = 0; i < 15; i++) {
            if (radius_micron <= table_radius_bin(i)) { return i; }
        }
        return i;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT table_ratio_bin ( const int a_i  ) const noexcept
    {
        static const RT vec[21] = {RT(0.00),
                                   RT(0.05),
                                   RT(0.10),
                                   RT(0.15),
                                   RT(0.20),
                                   fourth,
                                   RT(0.30),
                                   RT(0.35),
                                   RT(0.40),
                                   RT(0.45),
                                   RT(0.50),
                                   RT(0.55),
                                   RT(0.60),
                                   RT(0.65),
                                   RT(0.70),
                                   RT(0.75),
                                   RT(0.80),
                                   RT(0.85),
                                   RT(0.90),
                                   RT(0.95),
                                   RT(1.00)};
        return vec[a_i];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int table_ratio_bin ( const RT a_r  ) const noexcept
    {
        int i;
        for (i = 1; i < 20; i++) {
            if (a_r <= table_ratio_bin(i)) { return i; }
        }
        return i;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT table_collision_eff ( const int a_i,
                          const int a_j  ) const noexcept
    {
        const RT eff_table[21][15] =
            { {RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010),RT(0.0010)},
              {RT(0.0030),RT(0.0030),RT(0.0030),RT(0.0040),RT(0.0050),RT(0.0050),RT(0.0050),RT(0.0100),RT(0.1000),RT(0.0500),RT(0.2000),RT(0.5000),RT(0.7700),RT(0.8700),RT(0.9700)},
              {RT(0.0070),RT(0.0070),RT(0.0070),RT(0.0080),RT(0.0090),RT(0.0100),RT(0.0100),RT(0.0700),RT(0.4000),RT(0.4300),RT(0.5800),RT(0.7900),RT(0.9300),RT(0.9600),RT(1.0000)},
              {RT(0.0090),RT(0.0090),RT(0.0090),RT(0.0120),RT(0.0150),RT(0.0100),RT(0.0200),RT(0.2800),RT(0.6000),RT(0.6400),RT(0.7500),RT(0.9100),RT(0.9700),RT(0.9800),RT(1.0000)},
              {RT(0.0140),RT(0.0140),RT(0.0140),RT(0.0150),RT(0.0160),RT(0.0300),RT(0.0600),RT(0.5000),RT(0.7000),RT(0.7700),RT(0.8400),RT(0.9500),RT(0.9700),RT(1.0000),RT(1.0000)},
              {RT(0.0170),RT(0.0170),RT(0.0170),RT(0.0200),RT(0.0220),RT(0.0600),RT(0.1000),RT(0.6200),RT(0.7800),RT(0.8400),RT(0.8800),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0300),RT(0.0300),RT(0.0240),RT(0.0220),RT(0.0320),RT(0.0620),RT(0.2000),RT(0.6800),RT(0.8300),RT(0.8700),RT(0.9000),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0250),RT(0.0250),RT(0.0250),RT(0.0360),RT(0.0430),RT(0.1300),RT(0.2700),RT(0.7400),RT(0.8600),RT(0.8900),RT(0.9200),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0270),RT(0.0270),RT(0.0270),RT(0.0400),RT(0.0520),RT(0.2000),RT(0.4000),RT(0.7800),RT(0.8800),RT(0.9000),RT(0.9400),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0300),RT(0.0300),RT(0.0300),RT(0.0470),RT(0.0640),RT(0.2500),RT(0.5000),RT(0.8000),RT(0.9000),RT(0.9100),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0400),RT(0.0400),RT(0.0330),RT(0.0370),RT(0.0680),RT(0.2400),RT(0.5500),RT(0.8000),RT(0.9000),RT(0.9100),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0350),RT(0.0350),RT(0.0350),RT(0.0550),RT(0.0790),RT(0.2900),RT(0.5800),RT(0.8000),RT(0.9000),RT(0.9100),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0370),RT(0.0370),RT(0.0370),RT(0.0620),RT(0.0820),RT(0.2900),RT(0.5900),RT(0.7800),RT(0.9000),RT(0.9100),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0370),RT(0.0370),RT(0.0370),RT(0.0600),RT(0.0800),RT(0.2900),RT(0.5800),RT(0.7700),RT(0.8900),RT(0.9100),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0370),RT(0.0370),RT(0.0370),RT(0.0410),RT(0.0750),RT(0.2500),RT(0.5400),RT(0.7600),RT(0.8800),RT(0.9200),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0370),RT(0.0370),RT(0.0370),RT(0.0520),RT(0.0670),RT(0.2500),RT(0.5100),RT(0.7700),RT(0.8800),RT(0.9300),RT(0.9700),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0370),RT(0.0370),RT(0.0370),RT(0.0470),RT(0.0570),RT(0.2500),RT(0.4900),RT(0.7700),RT(0.8900),RT(0.9500),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000),RT(1.0000)},
              {RT(0.0360),RT(0.0360),RT(0.0360),RT(0.0420),RT(0.0480),RT(0.2300),RT(0.4700),RT(0.7800),RT(0.9200),RT(1.0000),RT(1.0200),RT(1.0200),RT(1.0200),RT(1.0200),RT(1.0200)},
              {RT(0.0400),RT(0.0400),RT(0.0350),RT(0.0330),RT(0.0400),RT(0.1120),RT(0.4500),RT(0.7900),RT(1.0100),RT(1.0300),RT(1.0400),RT(1.0400),RT(1.0400),RT(1.0400),RT(1.0400)},
              {RT(0.0330),RT(0.0330),RT(0.0330),RT(0.0330),RT(0.0330),RT(0.1190),RT(0.4700),RT(0.9500),RT(1.3000),RT(1.7000),RT(2.3000),RT(2.3000),RT(2.3000),RT(2.3000),RT(2.3000)},
              {RT(0.0270),RT(0.0270),RT(0.0270),RT(0.0270),RT(0.0270),RT(0.1250),RT(0.5200),RT(1.4000),RT(2.3000),RT(3.0000),RT(4.0000),RT(4.0000),RT(4.0000),RT(4.0000),RT(4.0000)} };
        return eff_table[a_i][a_j];
    }


    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT table_collision_kernel ( const RT a_radius_1,
               const RT a_radius_2,
               const RT* const a_velocity_1,
               const RT* const a_velocity_2,
               const RT* const a_position_1,
               const RT* const a_position_2,
               const CloudDropRelativeVelocityType a_velocity_kind  ) const noexcept
    {
        auto r1 = std::max( a_radius_1, a_radius_2 );
        auto r2 = std::min( a_radius_1, a_radius_2 );
        auto ratio = r2 / r1;
        auto radius_sum = r1 + r2;

        int irr = table_radius_bin(r1);
        int iqq = table_ratio_bin(ratio);

        RT pair_rate_factor = RT(1.0);

        if( irr >= 15 ) {

            RT q  =   ( ratio                  - table_ratio_bin(iqq-1) )
                    / ( table_ratio_bin(iqq) - table_ratio_bin(iqq-1) );

            RT ek =   (RT(1.0)-q) * table_collision_eff(iqq-1,14)
                    + q       * table_collision_eff(iqq  ,14);

            pair_rate_factor = std::min( ek, RT(1.0) );

        } else if ((irr >= 1) && (irr < 15)) {

            RT p =   ( r1*RT(1.0e6)              - table_radius_bin(irr-1) )
                   / ( table_radius_bin(irr) - table_radius_bin(irr-1) );

            RT q =   ( ratio                  - table_ratio_bin(iqq-1) )
                   / ( table_ratio_bin(iqq) - table_ratio_bin(iqq-1) );

            pair_rate_factor =   (RT(1.0)-p) * (RT(1.0)-q) * table_collision_eff(iqq-1,irr-1)
                     + p       * (RT(1.0)-q) * table_collision_eff(iqq-1,irr  )
                     + (RT(1.0)-p) * q       * table_collision_eff(iqq  ,irr-1)
                     + p       * q       * table_collision_eff(iqq  ,irr  );

        } else {

            RT q =  ( ratio                  - table_ratio_bin(iqq-1) )
                  / ( table_ratio_bin(iqq) - table_ratio_bin(iqq-1) );

            pair_rate_factor =   (RT(1.0)-q) * table_collision_eff(iqq-1,0)
                     + q       * table_collision_eff(iqq  ,0);

        }
        pair_rate_factor *= (PI*radius_sum*radius_sum);

        const RT dv = pairSpeedMagnitude(a_velocity_1, a_velocity_2, a_position_1, a_position_2, a_velocity_kind);

        return pair_rate_factor*dv;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT brownian_coag_kernel ( const RT a_radius_1,
                                 const RT a_radius_2,
                                 const RT a_drop_mass_1,
                                 const RT a_drop_mass_2,
                                 const RT a_press_mf,
                                 const RT a_temp_mf   ) const noexcept
    {
        RT drop_diameter_1 = 2*a_radius_1;
        RT drop_diameter_2 = 2*a_radius_2;

        RT coal_pressure = a_press_mf;
        RT air_temperature = a_temp_mf;

        RT Temp_Celsius = air_temperature - RT(273.15);
        RT air_visc_crs = RT(0.0);
        if( Temp_Celsius >= RT(0.0) ) {
            air_visc_crs = ( RT(1.7180) + RT(4.9E-3)*Temp_Celsius ) * RT(1.E-5);
        } else {
            air_visc_crs = ( RT(1.7180) + RT(4.9E-3)*Temp_Celsius -RT(1.2E-5)*Temp_Celsius*Temp_Celsius ) * RT(1.E-5);
        }

        RT gas_mean_free_path = (two*air_visc_crs) / (coal_pressure*std::sqrt(RT(8.0)*air_molar_mass/(PI*molec_kinetic_k*particles_per_mole*air_temperature)));

        RT dtmp = RT(0.0);

        dtmp   = RT(1.2570) + RT(0.40) * exp(-RT(0.550)*drop_diameter_1/gas_mean_free_path);
        RT slip_factor_1 = RT(1.0) + (RT(2.0)*gas_mean_free_path*dtmp)/(drop_diameter_1);
        dtmp   = RT(1.2570) + RT(0.40) * exp(-RT(0.550)*drop_diameter_2/gas_mean_free_path);
        RT slip_factor_2 = RT(1.0) + (RT(2.0)*gas_mean_free_path*dtmp)/(drop_diameter_2);

        dtmp = (molec_kinetic_k*air_temperature)/(RT(3.0)*PI*air_visc_crs);
        RT diffusivity_term_1 = dtmp * (slip_factor_1/drop_diameter_1);
        RT diffusivity_term_2 = dtmp * (slip_factor_2/drop_diameter_2);

        dtmp = (RT(8.0)*molec_kinetic_k*air_temperature)/PI;
        RT thermal_speed_1 = std::sqrt(dtmp/a_drop_mass_1);
        RT thermal_speed_2 = std::sqrt(dtmp/a_drop_mass_2);

        dtmp = RT(8.0)/PI;
        RT particle_mean_free_path_1 = dtmp * (diffusivity_term_1/thermal_speed_1);
        RT particle_mean_free_path_2 = dtmp * (diffusivity_term_2/thermal_speed_2);

        RT diam_lambda_sumsq_1 = drop_diameter_1*drop_diameter_1+particle_mean_free_path_1*particle_mean_free_path_1;
        dtmp = (drop_diameter_1+particle_mean_free_path_1)*(drop_diameter_1+particle_mean_free_path_1)*(drop_diameter_1+particle_mean_free_path_1)
               - diam_lambda_sumsq_1*std::sqrt(diam_lambda_sumsq_1);
        RT path_term_1 = dtmp/(RT(3.0)*drop_diameter_1*particle_mean_free_path_1) - drop_diameter_1;
        RT diam_lambda_sumsq_2 = drop_diameter_2*drop_diameter_2+particle_mean_free_path_2*particle_mean_free_path_2;
        dtmp = (drop_diameter_2+particle_mean_free_path_2)*(drop_diameter_2+particle_mean_free_path_2)*(drop_diameter_2+particle_mean_free_path_2)
               - diam_lambda_sumsq_2*std::sqrt(diam_lambda_sumsq_2);
        RT path_term_2 = dtmp/(RT(3.0)*drop_diameter_2*particle_mean_free_path_2) - drop_diameter_2;

        RT diameter_sum = drop_diameter_1 + drop_diameter_2;
        RT diffusivity_sum   = diffusivity_term_1   + diffusivity_term_2;
        RT combined_speed   = std::sqrt( thermal_speed_1*thermal_speed_1 + thermal_speed_2*thermal_speed_2 );
        RT path_term_sum   = std::sqrt( RT(2.0)*path_term_1*path_term_1 + RT(2.0)*path_term_2*path_term_2 );

        dtmp = diameter_sum/(diameter_sum+RT(2.0)*path_term_sum) + (RT(8.0)*diffusivity_sum)/(diameter_sum*combined_speed);
        RT k12 = RT(2.0)*PI * diameter_sum*diffusivity_sum/dtmp;

        return k12;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT collision_efficiency_fit ( const RT a_sat_fraction,
                         const RT a_reynolds,
                         const RT a_froude    ) const noexcept
    {
        const RT A0 = -RT(0.1007);
        const RT A1 = -RT(0.358);
        const RT A2 =  RT(0.0261);
        const RT B0 =  RT(0.1465);
        const RT B1 =  RT(1.302);
        const RT B2 = -RT(0.607);
        const RT B3 =  RT(0.293);

        RT K0 = RT(0.0);
        if ( a_reynolds > RT(400.0)) {
            K0 = RT(0.21);
        } else {
            auto F = std::log(a_reynolds);
            auto G = A0 + A1*F + A2*F*F;
            K0 = std::exp(G);
        }

        auto z = std::log(a_froude/K0);
        auto H = std::max(B0 + B1*z + B2*z*z + B3*z*z*z,RT(0.0));
        auto yc0 = (RT(2.0)/PI)*std::atan(H);

        auto retval = (yc0+a_sat_fraction)*(yc0+a_sat_fraction) / ((RT(1.0)+a_sat_fraction)*(RT(1.0)+a_sat_fraction));
        return retval;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT RimingEff_Plate ( const RT a_reynolds,
                                  const RT a_froude    ) const noexcept
    {
        if (a_reynolds < RT(1.0)) {
            return RT(0.0);
        } else {

            auto reynolds_clamped = std::min(a_reynolds,RT(120.0));
            auto froude_clamped = std::min(a_froude,RT(35.0));
            auto reynolds_clamped_2 = reynolds_clamped*reynolds_clamped;
            auto reynolds_clamped_3 = reynolds_clamped_2*reynolds_clamped;
            auto reynolds_clamped_4 = reynolds_clamped_2*reynolds_clamped_2;
            auto reynolds_clamped_5 = reynolds_clamped_4*reynolds_clamped;
            auto K_t = -RT(5.07e-10)*reynolds_clamped_5
                       +RT(1.73e-7) *reynolds_clamped_4
                       -RT(2.17e-5) *reynolds_clamped_3
                       +RT(0.0013)  *reynolds_clamped_2
                       -RT(0.037)   *reynolds_clamped
                       +RT(0.8355);

            RT K_c = RT(0.0);
            if      (reynolds_clamped <=  RT(10.0)) { K_c = RT(1.250) * std::pow(reynolds_clamped, RT(-0.350)); }
            else if (reynolds_clamped <=  RT(40.0)) { K_c = RT(1.072) * std::pow(reynolds_clamped, RT(-0.301)); }
            else if (reynolds_clamped <= RT(120.0)) { K_c = RT(0.356) * std::pow(reynolds_clamped, RT(-0.003)); }

            auto retval = RT(0.0);
            if (froude_clamped <= RT(0.35)) {
                retval = RT(0.787) * std::pow(froude_clamped, RT(0.988)) * std::max(RT(0.263)*std::log(reynolds_clamped)-RT(0.264), RT(0.0));
            } else if(froude_clamped <= K_t) {
                retval = (RT(0.7475)*std::log10(froude_clamped)+RT(0.620)) * std::max(RT(0.263)*std::log(reynolds_clamped)-RT(0.264), RT(0.0));
            } else {
                auto E_1 = (RT(0.7475)*std::log10(K_t)+RT(0.620)) * std::max(RT(0.263)*std::log(reynolds_clamped)-RT(0.264), RT(0.0));
                auto E_2 = std::sqrt( std::max(RT(1.0) - RT(0.2)*(std::log10(froude_clamped/K_c)-std::sqrt(RT(5.0)))
                                                        *(std::log10(froude_clamped/K_c)-std::sqrt(RT(5.0))),
                                               RT(0.0)) );
                retval = std::max(E_1,E_2);
            }
            return retval;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT RimingEff_Column ( const RT a_reynolds,
                                   const RT a_froude    ) const noexcept
    {
        if (a_reynolds < RT(0.2)) {
            return RT(0.0);
        } else {

            auto reynolds_clamped = std::min(a_reynolds,RT(20.0));
            auto froude_clamped = std::min(a_froude,RT(20.0));

            auto K_t = RT(0.0);
            if (reynolds_clamped <= RT(2.0)) {
                K_t =   RT(0.0251)*reynolds_clamped*reynolds_clamped
                      - RT(0.0144)*reynolds_clamped
                      + RT(0.811);
            } else {
                K_t = -RT(0.0003)*reynolds_clamped*reynolds_clamped*reynolds_clamped
                      +RT(0.0124)*reynolds_clamped*reynolds_clamped
                      -RT(0.1634)*reynolds_clamped
                      +RT(1.0075);
            }

            auto column_amplitude = RT(0.0), K_c = RT(0.0);
            if (reynolds_clamped <= RT(1.7)) {
                column_amplitude = RT(0.7422) * std::pow(reynolds_clamped, RT(0.2111));
                K_c = RT(0.7797) * std::pow(reynolds_clamped, RT(-0.009));
            } else {
                column_amplitude = RT(0.8025) * std::pow(reynolds_clamped, RT(0.0604));
                K_c = RT(1.0916) * std::pow(reynolds_clamped, RT(-0.635));
            }

            auto retval = RT(0.0);
            if (froude_clamped <= K_t) {
                if (reynolds_clamped <= RT(3.0)) {
                    retval= RT(0.787) * std::pow(froude_clamped, RT(0.988)) * (-RT(0.0121)*reynolds_clamped*reynolds_clamped + RT(0.1297)*reynolds_clamped + RT(0.0598));
                } else {
                    retval = RT(0.787) * std::pow(froude_clamped, RT(0.988)) * (-RT(0.0005)*reynolds_clamped*reynolds_clamped + RT(0.1028)*reynolds_clamped + RT(0.0359));
                }
            } else {
                auto tmp = std::log10(froude_clamped/K_c)-std::sqrt(RT(3.5));
                retval = column_amplitude * std::sqrt( std::max(RT(1.0)-tmp*tmp/RT(3.5), RT(0.0)) );
            }
            return retval;
        }
    }

};

#endif
