#ifndef ATMSIM_INDEX_DEFINES_H_
#define ATMSIM_INDEX_DEFINES_H_

#include <AMReX_REAL.H>
#include <AMReX_Arena.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>


#define NUM_DRY_COMPS       3

#define NTRACERS_SMOKE 0

#ifdef ATMSIM_NUM_DUST_TRACERS
#define NTRACERS_DUST ATMSIM_NUM_DUST_TRACERS
#else
#define NTRACERS_DUST 0
#endif

#define NTRACERS   (1 + NTRACERS_DUST + NTRACERS_SMOKE)

#define NHUMID_max 11

#define NCOMP_HUMID_max (NUM_DRY_COMPS + NTRACERS + NHUMID_max)

#define NCOMP_max ((NUM_DRY_COMPS + NTRACERS + NHUMID_max) + 2*5)

#define NBOUNDARY_max ((NUM_DRY_COMPS + 1 + NHUMID_max + 1) + 2*5)

#define NPRIMITIVE_max ((NUM_DRY_COMPS + NTRACERS + NHUMID_max) + 2*5)

#define ConsDensity_comp       0
#define RhoPotTemp_comp  (ConsDensity_comp+1)
#define RhoTurbEnergy_comp     (ConsDensity_comp+2)

#define RhoTracer_comp (RhoTurbEnergy_comp+1)

#if (NTRACERS_DUST > 0)
#define RhoAerosol_comp   (RhoTracer_comp+1)
#endif
#define RhoMoist1_comp     (RhoTracer_comp+NTRACERS)
#define RhoMoist2_comp     (RhoMoist1_comp+1)
#define RhoMoist3_comp     (RhoMoist1_comp+2)
#define RhoMoist4_comp     (RhoMoist1_comp+3)
#define RhoMoist5_comp     (RhoMoist1_comp+4)
#define RhoMoist6_comp     (RhoMoist1_comp+5)
#define RhoMoist7_comp     (RhoMoist1_comp+6)
#define RhoMoist8_comp     (RhoMoist1_comp+7)
#define RhoMoist9_comp     (RhoMoist1_comp+8)
#define RhoMoist10_comp    (RhoMoist1_comp+9)
#define RhoMoist11_comp    (RhoMoist1_comp+10)

#define PrimPotTemp_comp   (RhoPotTemp_comp -1)
#define PrimTurbEnergy_comp      (RhoTurbEnergy_comp    -1)
#define PrimTracer_comp  (RhoTracer_comp-1)
#define PrimMoist1_comp      (RhoMoist1_comp-1)
#define PrimMoist2_comp      (RhoMoist2_comp-1)
#define PrimMoist3_comp      (RhoMoist3_comp-1)
#define PrimMoist4_comp      (RhoMoist4_comp-1)
#define PrimMoist5_comp      (RhoMoist5_comp-1)
#define PrimMoist6_comp      (RhoMoist6_comp-1)
#define PrimMoist7_comp      (RhoMoist7_comp-1)
#define PrimMoist8_comp      (RhoMoist8_comp-1)
#define PrimMoist9_comp      (RhoMoist9_comp-1)
#define PrimMoist10_comp     (RhoMoist10_comp-1)
#define PrimMoist11_comp     (RhoMoist11_comp-1)

namespace ReferenceProfile {
    enum {
        base_density_comp = 0,
        pbase_comp,
        ref_exner_comp,
        base_theta_comp,
        base_vapor_comp,
        num_comps
    };
}

namespace BoundaryFieldIds {
    enum {
        state_bc = 0,
        ConsDensity_bc_comp = 0,
        RhoPotTemp_bc_comp,
        RhoTurbEnergy_bc_comp,
        RhoTracer_bc_comp,
        RhoMoist1_bc_comp,
        RhoMoist2_bc_comp,
        RhoMoist3_bc_comp,
        RhoMoist4_bc_comp,
        RhoMoist5_bc_comp,
        RhoMoist6_bc_comp,
        RhoMoist7_bc_comp,
        RhoMoist8_bc_comp,
        RhoMoist9_bc_comp,
        RhoMoist10_bc_comp,
        RhoMoist11_bc_comp,
        x_vel_bc = NBOUNDARY_max,
        y_vel_bc = NBOUNDARY_max+1,
        z_vel_bc = NBOUNDARY_max+2,
        NumTypes
    };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int conserved_to_bc_comp (int n) noexcept
{
    if (n >= RhoTracer_comp && n < RhoTracer_comp + NTRACERS) { return BoundaryFieldIds::RhoTracer_bc_comp; }
    return (n >= RhoTracer_comp + NTRACERS) ? n - (NTRACERS - 1) : n;
}

AMREX_FORCE_INLINE
bool bc_comps_contiguous (int prev, int next) noexcept
{
    return next == prev + 1 && conserved_to_bc_comp(next) == conserved_to_bc_comp(prev) + 1;
}

namespace ReferenceBoundaryIds {
    enum {
        ref_density_bc_comp = 0,
          ref_pressure_bc_comp,
         ref_exner_bc_comp,
         ref_pot_temp_bc_comp,
         ref_vapor_bc_comp
    };
}

namespace InputBdyVars {
    enum {
        U  = 0,
        V  = 1,
        T  = 2,
        QV = 3,
        R  = 4,
        NumTypes
    };
}

namespace MesoBdyVars {
    enum {
        U  = 0,
        V  = 1,
        T  = 2,
        QV = 3,
        R  = 4,
        PH    ,
        MU    ,
        PC    ,
        NumTypes
    };
}

namespace MetInputBdyVars {
    enum {
        U  = 0,
        V  = 1,
        T  = 2,
        QV = 3,
        NumTypes
    };
}

namespace MetInputTmpSrcIds {
    enum {
        PotTemp = 0,
        QV    = 1,
        NumTypes
    };
}

namespace MetInputTmpDstIds {
    enum {
        P = 0,
        T = 1,
        PotTemp = 2,
        QV = 3,
        NumTypes
    };
}

namespace Vars {
    enum {
        cons = 0,
        xvel,
        yvel,
        zvel,
        NumTypes
    };
}

namespace PressureGradIds {
    enum {
        gpx = 0,
        gpy,
        gpz,
    };
}

namespace InteriorVarIds {
    enum {
        cons = 0,
        xmom,
        ymom,
        zmom,
        NumTypes
    };
}

namespace EddyCoeffIds {
    enum {
        Viscosity_h = 0,
        PotTemp_h,
        TurbEnergy_h,
        Tracer_h,
        Q_h,
        Viscosity_v,
        PotTemp_v,
        TurbEnergy_v,
        Tracer_v,
        Q_v,
        MixingLength,
        CountergradPotTemp_v,
        CountergradMoist_v,
        CountergradU_v,
        CountergradV_v,
        TurbReynolds,
        RANS_visc_coef,
        EddyViscCoeffPrime,
        ViscLimitRatio,
        RANS_BUOY_FREQ_SQ,
        ShearRate,
        NumEddyCoeffs
    };
}

enum struct ATMSIM_BC {
    symmetry,
    inflow,
    outflow,
    throughflow,
    high_order_outflow,
    open,
    viscous_wall,
    inviscid_wall,
    periodic,
    sfc_layer,
    undefined
};

namespace AtmSimBCType {
enum mathematicalBndryTypes : int {
    bogus            = -666,
    reflect_odd      = -1,
    int_dir          =  0,
    reflect_even     =  1,
    foextrap         =  2,
    ext_dir          =  3,
    hoextrap         =  4,
    sfc_layer    =  101,
    ext_dir_primitive     =  102,
    ext_dir_from_input =  103,
    neumann          =  104,
    neumann_int      =  105,
    open             =  106,
    ext_dir_flow_aware   =  107
};
}

enum struct AdvectionMethod : int {
    Symmetric_2nd  = 101,
    Upwind_Order3    = 102,
    Upwind_Order3_SemiLag = 103,
    Central_Order4  = 104,
    Upwind_Quintic    = 105,
    Symmetric_6th  = 106,
    Weno_Order3        = 107,
    Weno_Order3Z       = 108,
    Nonosc_5        = 109,
    Nonosc_5Z       = 110,
    Weno_Order3Mapped     = 111,
    Nonosc_7        = 112,
    Nonosc_7Z       = 113,
    Unknown       = 114
};
#endif
