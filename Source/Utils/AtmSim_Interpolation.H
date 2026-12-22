#ifndef ATMSIM_INTERPOLATE_H_
#define ATMSIM_INTERPOLATE_H_

#include "AtmSim_StateData.H"
#include "ATMSIM_Interpolation_Stencils.H"
#include "ATMSIM_Interpolation_NONOSCIL.H"
#include "ATMSIM_Interpolation_NONOSCIL_Z.H"


AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
bool
isSupportedAdvScheme (const AdvectionMethod transport_kind) noexcept
{
    return transport_kind == AdvectionMethod::Symmetric_2nd ||
           transport_kind == AdvectionMethod::Upwind_Order3   ||
           transport_kind == AdvectionMethod::Central_Order4 ||
           transport_kind == AdvectionMethod::Upwind_Quintic   ||
           transport_kind == AdvectionMethod::Symmetric_6th;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
stencilFaceVal (amrex::Real avg1,  amrex::Real avg2,  amrex::Real mean3,
                 amrex::Real gap1, amrex::Real gap2, amrex::Real gap3,
                 amrex::Real bias_scaled, const AdvectionMethod transport_kind)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        isSupportedAdvScheme(transport_kind),
        "stencilFaceVal only supports Symmetric_2nd, Upwind_Order3, Central_Order4, Upwind_Quintic, and Symmetric_6th");

    amrex::Real resultVal(amrex::Real(0));
    if (transport_kind == AdvectionMethod::Symmetric_2nd) {
        resultVal = half_value * avg1;
    } else if (transport_kind == AdvectionMethod::Upwind_Order3) {
        resultVal = (amrex::Real(7.0)/amrex::Real(12.0))*avg1 -(amrex::Real(1)/amrex::Real(12.0))*avg2 + (bias_scaled/amrex::Real(12.0))*(gap2 - amrex::Real(3)*gap1);
    } else if (transport_kind == AdvectionMethod::Central_Order4) {
        resultVal = (amrex::Real(7.0)/amrex::Real(12.0))*avg1 -(amrex::Real(1)/amrex::Real(12.0))*avg2;
    } else if (transport_kind == AdvectionMethod::Upwind_Quintic) {
        resultVal = (amrex::Real(37.0)/amrex::Real(60.0))*avg1 -(amrex::Real(2)/amrex::Real(15.0))*avg2 +(amrex::Real(1)/amrex::Real(60.0))*mean3
                          -(bias_scaled/amrex::Real(60.0))*(gap3 - amrex::Real(5.0)*gap2 + amrex::Real(10.0)*gap1);
    } else if (transport_kind == AdvectionMethod::Symmetric_6th) {
        resultVal = (amrex::Real(37.0)/amrex::Real(60.0))*avg1 -(amrex::Real(2)/amrex::Real(15.0))*avg2 +(amrex::Real(1)/amrex::Real(60.0))*mean3;
    } else {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            false,
            "stencilFaceVal only supports Symmetric_2nd, Upwind_Order3, Central_Order4, Upwind_Quintic, and Symmetric_6th");
    }
    return resultVal;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ReconstructInX (int i, int j, int k, const amrex::Array4<const amrex::Real>& qty,
                int quantity_index, amrex::Real upw, const AdvectionMethod transport_kind)
{

    if (transport_kind == AdvectionMethod::Symmetric_2nd) {
        return half_value * (qty(i,j,k,quantity_index) + qty(i-1,j,k,quantity_index));
    } else {

        amrex::Real avg1 = amrex::Real(0); amrex::Real avg2 = amrex::Real(0); amrex::Real mean3 = amrex::Real(0);
        amrex::Real gap1 = amrex::Real(0); amrex::Real gap2 = amrex::Real(0); amrex::Real gap3 = amrex::Real(0);
        amrex::Real bias_scaled = amrex::Real(0);
        if (upw != amrex::Real(0)) { bias_scaled = (upw > 0) ? amrex::Real(1) : -amrex::Real(1); }

        avg1  = (qty(i, j, k, quantity_index) + qty(i-1, j, k, quantity_index));
        gap1 = (qty(i, j, k, quantity_index) - qty(i-1, j, k, quantity_index));
        avg2  = (qty(i+1, j, k, quantity_index) + qty(i-2, j, k, quantity_index));
        gap2 = (qty(i+1, j, k, quantity_index) - qty(i-2, j, k, quantity_index));
        if (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th)
        {
            mean3  = (qty(i+2, j, k, quantity_index) + qty(i-3, j, k, quantity_index));
            gap3 = (qty(i+2, j, k, quantity_index) - qty(i-3, j, k, quantity_index));
        }
        return stencilFaceVal(avg1,avg2,mean3,gap1,gap2,gap3,bias_scaled,transport_kind);
    }
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ReconstructInY (int i, int j, int k, const amrex::Array4<const amrex::Real>& qty,
                int quantity_index, amrex::Real upw, const AdvectionMethod transport_kind)
{
    if (transport_kind == AdvectionMethod::Symmetric_2nd) {
        return half_value * (qty(i,j,k,quantity_index) + qty(i,j-1,k,quantity_index));
    } else {

        amrex::Real avg1; amrex::Real avg2; amrex::Real mean3 = amrex::Real(0);
        amrex::Real gap1; amrex::Real gap2; amrex::Real gap3 = amrex::Real(0);
        amrex::Real bias_scaled = amrex::Real(0);

        if (upw != amrex::Real(0)) { bias_scaled = (upw > 0) ? amrex::Real(1) : -amrex::Real(1); }

        avg1  = (qty(i, j  , k, quantity_index) + qty(i, j-1, k, quantity_index));
        gap1 = (qty(i, j  , k, quantity_index) - qty(i, j-1, k, quantity_index));
        avg2  = (qty(i, j+1, k, quantity_index) + qty(i, j-2, k, quantity_index));
        gap2 = (qty(i, j+1, k, quantity_index) - qty(i, j-2, k, quantity_index));
        if (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th)
        {
            mean3  = (qty(i, j+2, k, quantity_index) + qty(i, j-3, k, quantity_index));
            gap3 = (qty(i, j+2, k, quantity_index) - qty(i, j-3, k, quantity_index));
        }
        return stencilFaceVal(avg1,avg2,mean3,gap1,gap2,gap3,bias_scaled,transport_kind);
    }
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ReconstructInZ (int i, int j, int k, const amrex::Array4<const amrex::Real>& qty,
                int quantity_index, amrex::Real upw, const AdvectionMethod transport_kind)
{
    if (transport_kind == AdvectionMethod::Symmetric_2nd) {
        return half_value * (qty(i,j,k,quantity_index) + qty(i,j,k-1,quantity_index));
    } else {

        amrex::Real avg1 = amrex::Real(0); amrex::Real avg2 = amrex::Real(0); amrex::Real mean3 = amrex::Real(0);
        amrex::Real gap1 = amrex::Real(0); amrex::Real gap2 = amrex::Real(0); amrex::Real gap3 = amrex::Real(0);
        amrex::Real bias_scaled = amrex::Real(0);
        if (upw != amrex::Real(0)) { bias_scaled = (upw > 0) ? amrex::Real(1) : -amrex::Real(1); }

        avg1  = (qty(i, j, k  , quantity_index) + qty(i, j, k-1, quantity_index));
        gap1 = (qty(i, j, k  , quantity_index) - qty(i, j, k-1, quantity_index));
        avg2  = (qty(i, j, k+1, quantity_index) + qty(i, j, k-2, quantity_index));
        gap2 = (qty(i, j, k+1, quantity_index) - qty(i, j, k-2, quantity_index));
        if (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th)
        {
            mean3  = (qty(i, j, k+2, quantity_index) + qty(i, j, k-3, quantity_index));
            gap3 = (qty(i, j, k+2, quantity_index) - qty(i, j, k-3, quantity_index));
        }
        return stencilFaceVal(avg1,avg2,mean3,gap1,gap2,gap3,bias_scaled,transport_kind);
    }
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
StaggerPertToFace (int i, int j, int k,
                         const amrex::Array4<const amrex::Real>& qty,
                         int quantity_index, amrex::Real upw, Coord coordDir,
                         const AdvectionMethod transport_kind, const amrex::Array4<const amrex::Real>& ref_density_arr)
{
    amrex::Real avg1 = amrex::Real(0); amrex::Real avg2 = amrex::Real(0); amrex::Real mean3 = amrex::Real(0);
    amrex::Real gap1 = amrex::Real(0); amrex::Real gap2 = amrex::Real(0); amrex::Real gap3 = amrex::Real(0);
    amrex::Real bias_scaled = amrex::Real(0);

    if (upw != amrex::Real(0)) { bias_scaled = (upw > 0) ? amrex::Real(1) : -amrex::Real(1); }

    if (coordDir == Coord::x) {
        avg1  = (qty(i  , j, k, quantity_index) + qty(i-1, j, k, quantity_index));
        avg1 -= (ref_density_arr(i,j,k) + ref_density_arr(i-1,j,k));
        gap1 = (qty(i  , j, k, quantity_index) - qty(i-1, j, k, quantity_index));
        gap1 -= (ref_density_arr(i,j,k) - ref_density_arr(i-1,j,k));
        if (transport_kind != AdvectionMethod::Symmetric_2nd)
        {
            avg2  = (qty(i+1, j, k, quantity_index) + qty(i-2, j, k, quantity_index));
            avg2 -= (ref_density_arr(i+1,j,k) + ref_density_arr(i-2,j,k));
            gap2 = (qty(i+1, j, k, quantity_index) - qty(i-2, j, k, quantity_index));
            gap2 -= (ref_density_arr(i+1,j,k) - ref_density_arr(i-2,j,k));
        }
        if (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th)
        {
            mean3  = (qty(i+2, j, k, quantity_index) + qty(i-3, j, k, quantity_index));
            mean3 -= (ref_density_arr(i+2,j,k) + ref_density_arr(i-3,j,k));
            gap3 = (qty(i+2, j, k, quantity_index) - qty(i-3, j, k, quantity_index));
            gap3 -= (ref_density_arr(i+2,j,k) - ref_density_arr(i-3,j,k));
        }
    } else if (coordDir == Coord::y) {
        avg1  = (qty(i, j  , k, quantity_index) + qty(i, j-1, k, quantity_index));
        avg1 -= (ref_density_arr(i,j,k) + ref_density_arr(i,j-1,k));
        gap1 = (qty(i, j  , k, quantity_index) - qty(i, j-1, k, quantity_index));
        gap1 -= (ref_density_arr(i,j,k) - ref_density_arr(i,j-1,k));
        if (transport_kind != AdvectionMethod::Symmetric_2nd)
        {
            avg2  = (qty(i, j+1, k, quantity_index) + qty(i, j-2, k, quantity_index));
            avg2 -= (ref_density_arr(i,j+1,k) + ref_density_arr(i,j-2,k));
            gap2 = (qty(i, j+1, k, quantity_index) - qty(i, j-2, k, quantity_index));
            gap2 -= (ref_density_arr(i,j+1,k) - ref_density_arr(i,j-2,k));
        }
        if (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th)
        {
            mean3  = (qty(i, j+2, k, quantity_index) + qty(i, j-3, k, quantity_index));
            mean3 -= (ref_density_arr(i,j+2,k) + ref_density_arr(i,j-3,k));
            gap3 = (qty(i, j+2, k, quantity_index) - qty(i, j-3, k, quantity_index));
            gap3 -= (ref_density_arr(i,j+2,k) - ref_density_arr(i,j-3,k));
        }
    } else {
        avg1  = (qty(i, j, k  , quantity_index) + qty(i, j, k-1, quantity_index));
        gap1 = (qty(i, j, k  , quantity_index) - qty(i, j, k-1, quantity_index));
        avg1  -= (ref_density_arr(i,j,k) + ref_density_arr(i,j,k-1));
        gap1 -= (ref_density_arr(i,j,k) - ref_density_arr(i,j,k-1));

        if (transport_kind != AdvectionMethod::Symmetric_2nd)
        {
            avg2  = (qty(i, j, k+1, quantity_index) + qty(i, j, k-2, quantity_index));
            gap2 = (qty(i, j, k+1, quantity_index) - qty(i, j, k-2, quantity_index));
            avg2  -= (ref_density_arr(i,j,k+1) + ref_density_arr(i,j,k-2));
            gap2 -= (ref_density_arr(i,j,k+1) - ref_density_arr(i,j,k-2));
        }
        if (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th)
        {
            mean3  = (qty(i, j, k+2, quantity_index) + qty(i, j, k-3, quantity_index));
            gap3 = (qty(i, j, k+2, quantity_index) - qty(i, j, k-3, quantity_index));
            mean3  -= (ref_density_arr(i,j,k+2) + ref_density_arr(i,j,k-3));
            gap3 -= (ref_density_arr(i,j,k+2) - ref_density_arr(i,j,k-3));
        }
    }

    return stencilFaceVal(avg1,avg2,mean3,gap1,gap2,gap3,bias_scaled,transport_kind);
}
#endif
