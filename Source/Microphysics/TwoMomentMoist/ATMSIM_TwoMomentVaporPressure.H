#include <string>
#include <vector>
#include <memory>
#include <complex>
#include <cmath>

#include <AMReX_Math.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_TableData.H>
#include <AMReX_MultiFabUtil.H>

#include "ATMSIM.H"
#include "AtmSim_NumConst.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_TwoMomentScheme.H"

using namespace amrex;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
eval_sat_vapor_pres (const amrex::Real T, const int type,
                                const bool use_common_sat = false,
                                const SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor)
{
    if (use_common_sat) {
        return Real(100.0) * ((type == 1) ? atmsim_satvp_mixed(T, saturation_formula)
                                          : atmsim_satvp_water(T, saturation_formula));
    }

    amrex::Real poly_sat_pressure = Real(0);
    amrex::Real t_celsius = T - Real(273.15);

    if (type == 1) {
        if (T >= Real(195.8)) {
            const amrex::Real a0i = Real(6.11147274);
            const amrex::Real a1i = Real(0.503160820);
            const amrex::Real a2i = Real(0.188439774e-1);
            const amrex::Real a3i = Real(0.420895665e-3);
            const amrex::Real a4i = Real(0.615021634e-5);
            const amrex::Real a5i = Real(0.602588177e-7);
            const amrex::Real a6i = Real(0.385852041e-9);
            const amrex::Real a7i = Real(0.146898966e-11);
            const amrex::Real a8i = Real(0.252751365e-14);

            poly_sat_pressure = a0i + t_celsius*(a1i + t_celsius*(a2i + t_celsius*(a3i + t_celsius*(a4i + t_celsius*(a5i + t_celsius*(a6i + t_celsius*(a7i + a8i*t_celsius)))))));
            poly_sat_pressure *= Real(100.0);
        } else {
            poly_sat_pressure = std::pow(Real(10.0), (-Real(9.09718)*(Real(273.16)/T-one) - Real(3.56654)*std::log10(Real(273.16)/T) +
                                             Real(0.876793)*(one-T/Real(273.16)) + std::log10(Real(6.1071)))) * Real(100.0);
        }
    } else {
      if (T >= Real(202.0)) {
        const amrex::Real a0 = Real(6.11239921);
        const amrex::Real a1 = Real(0.443987641);
        const amrex::Real a2 = Real(0.142986287e-1);
        const amrex::Real a3 = Real(0.264847430e-3);
        const amrex::Real a4 = Real(0.302950461e-5);
        const amrex::Real a5 = Real(0.206739458e-7);
        const amrex::Real a6 = Real(0.640689451e-10);
        const amrex::Real a7 = -Real(0.952447341e-13);
        const amrex::Real a8 = -Real(0.976195544e-15);

        poly_sat_pressure = a0 + t_celsius*(a1 + t_celsius*(a2 + t_celsius*(a3 + t_celsius*(a4 + t_celsius*(a5 + t_celsius*(a6 + t_celsius*(a7 + a8*t_celsius)))))));
        poly_sat_pressure *= Real(100.0);
      } else {
        poly_sat_pressure = std::pow(Real(10.0), (-Real(7.90298)*(Real(373.16)/T-one) + Real(5.02808)*std::log10(Real(373.16)/T) -
                                  Real(1.3816e-7)*(std::pow(Real(10.0), (Real(11.344)*(one-T/Real(373.16))))-one) +
                                  Real(8.1328e-3)*(std::pow(Real(10.0), (-Real(3.49149)*(Real(373.16)/T-one)))-one) +
                                  std::log10(Real(1013.246)))) * Real(100.0);
      }
    }

    return poly_sat_pressure;
}
