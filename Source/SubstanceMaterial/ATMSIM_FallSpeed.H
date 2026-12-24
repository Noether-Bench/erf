#ifndef FALLSPEED_H
#define FALLSPEED_H

#include <cmath>
#include <AMReX_Gpu.H>
#include "AtmSim_Constants.H"

template <typename RT  >
struct FallSpeed
{
    RT m_water_density;
    RT m_ice_density;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    auto airViscosity ( const RT a_T   ) const noexcept
    {
        RT Temp_Celsius = a_T - RT(273.15);
        RT viscosity = RT(0.0);
        if (Temp_Celsius >= RT(0)) {
            viscosity = (RT(1.7180) + RT(4.9e-3)*Temp_Celsius) * RT(1.0e-4);
        } else {
            viscosity = (  RT(1.7180) + RT(4.9e-3)*Temp_Celsius
                         - RT(1.2e-5)*Temp_Celsius*Temp_Celsius     ) * RT(1.0e-4);
        }
        return viscosity;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT SquareRadiusLaw ( const RT a_r) const noexcept
    {
        static const RT k1 = RT(1.233e8);
        return (k1 * a_r * a_r);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT PowerLawRain ( const RT a_r) const noexcept
    {
        static const RT a = RT(3.778);
        static const RT b = RT(0.67);
        RT D = RT(2)*a_r*RT(1000);
        return a*(std::exp(b*std::log(D)));
    }

    AMREX_GPU_HOST_DEVICE
    RT DragRegimeRain ( const RT a_r,
                        const RT a_gas_density,
                        const RT a_P,
                        const RT a_T        ) const noexcept
    {
        RT ref_free_path = RT(6.62E-6);
        RT ref_viscosity = RT(1.818E-4);
        RT ref_press = RT(1013.25);
        RT ref_temp = RT(293.15);

        RT Press_hPa = a_P / RT(100.0);
        RT particle_span_cm = RT(2.0)*std::min(a_r,RT(0.004))*RT(100.0);
        RT particle_density_cgs = m_water_density/RT(1000.0);
        RT air_density_cgs = a_gas_density/RT(1000.0);
        RT accel_cgs = GRAVITY_ACCEL * RT(100);

        RT buoyant_weight = accel_cgs * ( particle_density_cgs - air_density_cgs );
        RT viscosity = airViscosity(a_T);

        RT term_vel_cgs = RT(0.0);
        if (particle_span_cm < RT(1.9e-3)) {
            RT free_path = ref_free_path * (viscosity/ref_viscosity) * (ref_press/Press_hPa) * std::sqrt(a_T/ref_temp);
            RT c1  = buoyant_weight / (RT(18.0)*viscosity);
            RT csc = RT(1.0) + RT(2.510) * (free_path/particle_span_cm);
            term_vel_cgs = c1 * csc * particle_span_cm * particle_span_cm;
        } else if (particle_span_cm < RT(1.07e-1)) {
            RT free_path = ref_free_path * (viscosity/ref_viscosity) * (ref_press/Press_hPa) * std::sqrt(a_T/ref_temp);
            RT c2 = air_density_cgs * (RT(4.0)*buoyant_weight)/(RT(three)*viscosity*viscosity);
            RT nda = c2 * particle_span_cm * particle_span_cm * particle_span_cm;
            RT csc = RT(1.0) + RT(2.510) * ( free_path / particle_span_cm );
            RT nre = csc * std::exp(fit_poly_mid(std::log(nda)));
            term_vel_cgs = (viscosity*nre)/(air_density_cgs*particle_span_cm);
        } else {
            RT tau = RT(1.0) - a_T/RT(647.0960);
            RT sigma = RT(0.2358) * std::exp( RT(1.2560)*std::log(tau) )
                                * ( RT(1.0) - RT(0.6250)*tau );
            if( a_T<RT(267.5) ) {
                tau = std::tanh( (a_T-RT(243.9))/RT(35.35) );
                sigma = sigma - RT(2.854E-3) * tau + RT(1.666E-3);
            }
            sigma = sigma * RT(1.E+3);
            RT c3 = (RT(4.0)*buoyant_weight)/(RT(three)*sigma);
            RT eotvos_number = c3 * particle_span_cm * particle_span_cm;
            RT npp =    (air_density_cgs*air_density_cgs) * (sigma*sigma*sigma)
                        / (buoyant_weight*viscosity*viscosity*viscosity*viscosity);
            npp = std::exp( std::log(npp)/RT(6.0) );
            RT nre = npp * std::exp(fit_poly_large(std::log(eotvos_number*npp)));
            term_vel_cgs = (viscosity*nre)/(air_density_cgs*particle_span_cm);
        }

        term_vel_cgs /= RT(100.0);
        return term_vel_cgs;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT fit_poly_mid ( const RT a_x  ) const noexcept
    {
        RT x1 = a_x;
        RT x2 = x1 * x1;
        RT x3 = x1 * x2;
        RT y = - RT(0.318657E+1)
               + RT(0.9926960)    * x1
               - RT(0.153193E-2)  * x2
               - RT(0.987059E-3)  * x3
               - RT(0.578878e-3)  * x2*x2
               + RT(0.855176E-4)  * x3*x2
               - RT(0.327815E-5)  * x3*x3;
        return y;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT fit_poly_large ( const RT a_x  ) const noexcept
    {
        RT x1 = a_x;
        RT x2 = x1 * x1;
        RT x3 = x1 * x2;
        RT y = - RT(0.500015E+1)
               + RT(0.523778E+1)  * x1
               - RT(0.204914E+1)  * x2
               + RT(0.47529400)   * x3
               - RT(0.542819E-1)  * x2*x2
               + RT(0.238449E-2)  * x3*x2;
        return y;
    }

    AMREX_GPU_HOST_DEVICE
    RT IceCrystalFall ( const RT a_m,
                 const RT a_a,
                 const RT a_c,
                 const RT a_ice_bulk_density,
                 const RT a_gas_density,
                 const RT a_T        ) const noexcept
    {
        RT mu = RT(0.1) * airViscosity(a_T);

        auto phi = a_c / a_a;
        auto d = RT(2.0) * a_a;
        auto q = std::exp( std::exp(-phi) * std::log(a_ice_bulk_density/m_ice_density) );

        RT X0 = RT(2.8e06);
        auto t3 = RT(PI) * mu*mu * std::max(phi,RT(1.0)) * std::max(std::sqrt(std::sqrt(q)), q);
        auto X = (RT(8.0)*a_m*RT(GRAVITY_ACCEL)*a_gas_density) / t3;
        auto Xp = X * (RT(1.0) + (X/X0)*(X/X0)) / (RT(1.0) + RT(1.6)*(X/X0)*(X/X0));

        auto k = std::min( std::max(RT(0.82)+RT(0.18)*phi, RT(0.85)),
                           std::min( RT(0.37) + RT(0.63)/std::sqrt(phi),
                                     RT(1.33)/(std::max(std::log(phi),RT(0.0))+RT(1.19)) ));

        auto shape_poly = RT(3.76)-RT(8.41)*phi+RT(9.18)*phi*phi-RT(3.53)*phi*phi*phi;
        auto ShapeFactor = std::max( RT(1.0), std::min(RT(1.98), shape_poly) );

        auto C_PART_DRAG_SPH = std::max(RT(0.292)*k*ShapeFactor, RT(0.492) - RT(0.2)/std::sqrt(phi));
        auto C_PART_DRAG  = std::max(RT(1.0), q*(RT(1.46)*q-RT(0.46))) * C_PART_DRAG_SPH;
        auto C_OUTER_DRAG = RT(4.5) * k*k * std::max(phi, RT(1.0));

        auto t2 = RT(1.0) + C_PART_DRAG/(RT(6.0)*k) * std::sqrt(Xp/C_PART_DRAG);
        auto beta = std::sqrt(t2) - RT(1.0);
        auto DecayRate = (C_OUTER_DRAG-C_PART_DRAG) / (RT(4.0)*C_PART_DRAG);
        auto t1 = RT(1.0) + (RT(2.0)*beta*std::exp(-beta*DecayRate)) / ((RT(2.0)+beta)*(RT(1.0)+beta));
        auto Reynolds_No = (RT(6.0)*k/C_PART_DRAG) * beta*beta * t1;

        auto viscous_speed = (mu*Reynolds_No)/(a_gas_density*d);
        return viscous_speed;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT LiquidWeightCurve ( const RT a_liquid_frac   ) const noexcept
    {
        return RT(0.246)*a_liquid_frac + RT(0.754)*a_liquid_frac*a_liquid_frac*a_liquid_frac*a_liquid_frac*a_liquid_frac*a_liquid_frac*a_liquid_frac;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    RT MixedPhaseSpeed ( const RT a_ice_speed,
                         const RT a_rain_speed,
                         const RT a_liquid_frac       ) const noexcept
    {
        return a_ice_speed + (a_rain_speed - a_ice_speed) * LiquidWeightCurve(a_liquid_frac);
    }

};

#endif
