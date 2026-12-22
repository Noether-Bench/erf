#ifndef SUPERDROPLET_PC_RIME_PHYSICS_H_
#define SUPERDROPLET_PC_RIME_PHYSICS_H_

#include <cmath>
#include <algorithm>

#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>

#include "AtmSim_NumConst.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_SaturationUtils.H"
#include "ATMSIM_SuperDropletPhaseExchange.H"


namespace DropRiming
{
    using amrex::Real;
    using amrex::ParticleReal;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    auto airViscosity ( const ParticleReal a_T   )
    {
        auto Temp_Celsius = a_T - ParticleReal(melt_temp);
        ParticleReal dyn_viscosity = ParticleReal(zero);
        if( Temp_Celsius >= ParticleReal(zero) ) {
            dyn_viscosity = ( ParticleReal(1.7180) + ParticleReal(4.9E-3)*Temp_Celsius ) * ParticleReal(1.E-5);
        } else {
            dyn_viscosity = ( ParticleReal(1.7180) + ParticleReal(4.9E-3)*Temp_Celsius - ParticleReal(1.2E-5)*Temp_Celsius*Temp_Celsius ) * ParticleReal(1.E-5);
        }
        return dyn_viscosity;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    auto impactSpeedFit ( const ParticleReal a_reynolds,
                                                 const ParticleReal a_stokes    )
    {
        ParticleReal w(zero), w2(zero), w3(zero), w4(zero);
        if (a_stokes >= ParticleReal(0.1)) {
            w  = std::log10(a_stokes);
            w2 = w*w;
            w3 = w2*w;
            w4 = w3*w;
        }
        ParticleReal retval = ParticleReal(zero);
        if(a_reynolds < (ParticleReal(10.0)+ParticleReal(30.0))*ParticleReal(half_value)) {
            if (a_stokes < ParticleReal(0.4)) {
                retval = ParticleReal(zero);
            } else if (a_stokes<ParticleReal(10.0)) {
                retval = ParticleReal(0.1701) + ParticleReal(0.7246)*w + ParticleReal(0.2257)*w2 - ParticleReal(1.13)*w3 + ParticleReal(0.5756)*w4;
            } else {
                retval = ParticleReal(0.57);
            }
        } else if (a_reynolds < (ParticleReal(30.0)+ParticleReal(100.0))*ParticleReal(half_value)) {
            if (a_stokes < ParticleReal(0.1)) {
                retval = ParticleReal(zero);
            } else if (a_stokes < ParticleReal(10.0)) {
                retval = ParticleReal(0.2927) + ParticleReal(0.5085)*w - ParticleReal(0.03453)*w2 - ParticleReal(0.2184)*w3 + ParticleReal(0.03595)*w4;
            } else {
                retval = ParticleReal(0.59);
            }
        } else if (a_reynolds < (ParticleReal(100.0)+ParticleReal(300.0))*ParticleReal(half_value)) {
            if (a_stokes < ParticleReal(0.1)) {
              retval = ParticleReal(zero);
            } else if (a_stokes < ParticleReal(10.0)) {
                retval = ParticleReal(0.3272) + ParticleReal(0.4907)*w - ParticleReal(0.09452)*w2 - ParticleReal(0.1906)*w3 + ParticleReal(0.07105)*w4;
            } else {
                retval = ParticleReal(0.61);
            }
        } else {
            if (a_stokes < ParticleReal(0.1)) {
                retval = ParticleReal(zero);
            } else if (a_stokes < ParticleReal(10.0)) {
                retval = ParticleReal(0.356) + ParticleReal(0.4738)*w - ParticleReal(0.1233)*w2 - ParticleReal(0.1618)*w3 + ParticleReal(0.08087)*w4;
            } else {
                retval = ParticleReal(0.63);
            }
        }
        retval = std::max(retval,ParticleReal(zero));
        return retval;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    ParticleReal solveSurfaceTemp ( const ParticleReal a_T,
                                        const ParticleReal a_P,
                                        const ParticleReal a_vapor_mix,
                                        const ParticleReal a_D,
                                        const DropMassExchange_SV::massRate<ParticleReal>& a_mass_rate,
                                        const SaturationFormula a_saturation_method = SaturationFormula::PolyFitVapor  )
    {
        const Real esi = atmsim_satvp_ice(a_T, a_saturation_method);
        Real qsat_real = atmsim_satq_from_vp(esi, a_P/Real(100.0));
        ParticleReal saturation_mix = ParticleReal(qsat_real);
        auto supersat_frac  = a_vapor_mix/saturation_mix - ParticleReal(one);
        auto drho  = supersat_frac / (a_D * a_mass_rate.kinetic_diffusive_sum(a_T, ParticleReal(esi*Real(100.0)), a_D));
        auto dT = (a_mass_rate.L * a_D / a_mass_rate.K) * drho;
        return a_T + dT;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    auto rimeDensityFit ( const ParticleReal a_radius,
                                           const ParticleReal a_a,
                                           const ParticleReal a_c,
                                           const ParticleReal a_vel_water,
                                           const ParticleReal a_vel_ice,
                                           const ParticleReal a_drop_density,
                                           const ParticleReal a_D,
                                           const DropMassExchange_SV::massRate<ParticleReal>& a_mass_rate,
                                           const ParticleReal a_T,
                                           const ParticleReal a_medium_density,
                                           const ParticleReal a_P,
                                           const ParticleReal a_vapor_mix,
                                           const SaturationFormula a_saturation_method = SaturationFormula::PolyFitVapor  )
    {
        auto radius_um = a_radius * ParticleReal(1.0e6);
        auto mu = airViscosity(a_T);

        auto maxDim = ParticleReal(two) * std::max(a_a,a_c);
        auto Re = a_medium_density * maxDim * std::abs(a_vel_ice) / mu;
        auto eq_radius_i = std::cbrt(a_a*a_a*a_c);
        auto St = ParticleReal(two)*std::abs(a_vel_ice)*a_radius*a_radius*a_drop_density/(ParticleReal(9.0)*mu*eq_radius_i);

        auto impact_speed_ratio = impactSpeedFit(Re,St);
        auto impact_speed = std::abs(a_vel_ice - a_vel_water) * impact_speed_ratio;

        auto ice_surface_temp = std::min(ParticleReal(-0.01), solveSurfaceTemp(a_T,a_P,a_vapor_mix,a_D,a_mass_rate,a_saturation_method) - ParticleReal(melt_temp));
        auto riming_param = -radius_um * impact_speed/ice_surface_temp;

        ParticleReal rime_density = ParticleReal(zero);
        if ((ice_surface_temp <= ParticleReal(-5.0)) || (riming_param < ParticleReal(1.6))) {
            rime_density = ParticleReal(0.30) * std::pow(riming_param, ParticleReal(0.44));
        } else {
            riming_param = std::min(riming_param,ParticleReal(3.5));
            rime_density = std::exp(ParticleReal(-0.03115) - ParticleReal(1.7030)*riming_param + ParticleReal(0.9116)*riming_param*riming_param - ParticleReal(0.1224)*riming_param*riming_param*riming_param);
        }
        rime_density = std::min(ParticleReal(0.91),std::max(rime_density,ParticleReal(0.1))) * ParticleReal(1000.0);
        return rime_density;
    }

}

#endif
