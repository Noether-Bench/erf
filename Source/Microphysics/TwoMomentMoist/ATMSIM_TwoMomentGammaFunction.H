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
#include "AtmSim_MicrophysicsUtils.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_TwoMomentScheme.H"

using namespace amrex;

constexpr Real xxx = Real(0.9189385332046727417803297);
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real meso_gamma (amrex::Real x)
{

    int i, n;
    bool parity = false;
    amrex::Real fact, res, sum, gamma_split_point, gamma_arg_max, rational_denom, gamma_overflow_value, gamma_arg_tiny;
    amrex::Real rational_numer, y, y1, ysq, z;
    amrex::GpuArray<amrex::Real, 7> c;
    amrex::GpuArray<amrex::Real, 8> p;
    amrex::GpuArray<amrex::Real, 8> q;

    gamma_split_point = Real(12.0);

    gamma_arg_max = Real(35.040);
    gamma_arg_tiny = Real(1.18e-38);
    amrex::Real eps = Real(1.19e-7);
    gamma_overflow_value = Real(3.4e38);

    p[0] = -Real(1.71618513886549492533811e+0);
    p[1] =  Real(2.47656508055759199108314e+1);
    p[2] = -Real(3.79804256470945635097577e+2);
    p[3] =  Real(6.29331155312818442661052e+2);
    p[4] =  Real(8.66966202790413211295064e+2);
    p[5] = -Real(3.14512729688483675254357e+4);
    p[6] = -Real(3.61444134186911729807069e+4);
    p[7] =  Real(6.64561438202405440627855e+4);

    q[0] = -Real(3.08402300119738975254353e+1);
    q[1] =  Real(3.15350626979604161529144e+2);
    q[2] = -Real(1.01515636749021914166146e+3);
    q[3] = -Real(3.10777167157231109440444e+3);
    q[4] =  Real(2.25381184209801510330112e+4);
    q[5] =  Real(4.75584627752788110767815e+3);
    q[6] = -Real(1.34659959864969306392456e+5);
    q[7] = -Real(1.15132259675553483497211e+5);

    c[0] = -Real(1.910444077728e-03);
    c[1] = Real(8.4171387781295e-04);
    c[2] = -Real(5.952379913043012e-04);
    c[3] = Real(7.93650793500350248e-04);
    c[4] = -Real(2.777777777777681622553e-03);
    c[5] = Real(8.333333333333333331554247e-02);
    c[6] = Real(5.7083835261e-03);

    parity = false;
    fact = one;
    n = 0;
    y = x;


    if (y <= Real(0)) {
        y = -x;
        y1 = std::floor(y);
        res = y - y1;
        if (res != Real(0)) {
            if (y1 != std::floor(y1 * half_value) * Real(2))
                parity = true;
            Real pi=amrex::Math::pi<Real>();
            fact = -pi / std::sin(pi * res);
            y = y + one;
        }
        else {
            res = gamma_overflow_value;
            return res;
        }
    }

    if (y < eps) {
        if (y >= gamma_arg_tiny) {
            res = one / y;
        }
        else {
            res = gamma_overflow_value;
            return res;
        }
    }
    else if (y < gamma_split_point) {
        y1 = y;
        if (y < one) {
            z = y;
            y = y + one;
        }
        else {
            n = static_cast<int>(y) - 1;
            y = y - static_cast<amrex::Real>(n);
            z = y - one;
        }

        rational_numer = Real(0);
        rational_denom = one;
        for (i = 0; i < 8; i++) {
            rational_numer = (rational_numer + p[i]) * z;
            rational_denom = rational_denom * z + q[i];
        }
        res = rational_numer / rational_denom + one;

        if (y1 < y) {
            res = res / y1;
        }
        else if (y1 > y) {
            for (i = 0; i < n; i++) {
                res = res * y;
                y = y + one;
            }
        }
    }
    else {
        if (y <= gamma_arg_max) {
            ysq = y * y;
            sum = c[6];
            for (i = 0; i < 6; i++) {
                sum = sum / ysq + c[i];
            }
            sum = sum / y - y + xxx;
            sum = sum + (y - half_value) * std::log(y);
            res = std::exp(sum);
        }
        else {
            res = gamma_overflow_value;
            return res;
        }
    }

    if (parity) {
        res = -res;
    }
    if (fact != one) {
        res = fact / res;
    }

    return res;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real gamma_eval (Real x) {
  return meso_gamma(x);
}

