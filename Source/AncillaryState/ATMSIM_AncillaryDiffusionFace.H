#ifndef ATMSIM_ANCILLARY_DIFFUSION_FACE_H_
#define ATMSIM_ANCILLARY_DIFFUSION_FACE_H_

#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace atmsim_ancillary {

enum class FaceBoundaryType : int { Closed, Dirichlet, DirichletIfInflow };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
FaceAllowsFlux (const FaceBoundaryType kind, const bool minus_face_flag,
                     const amrex::Real carrier_fields) noexcept
{
    if (kind == FaceBoundaryType::Dirichlet) { return true; }
    if (kind == FaceBoundaryType::DirichletIfInflow) {
        return minus_face_flag ? carrier_fields >= amrex::Real(0.0) : carrier_fields <= amrex::Real(0.0);
    }
    return false;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
DomainFaceAllowsFlux (const bool minus_face_flag, const FaceBoundaryType boundary_type_lo,
                           const FaceBoundaryType boundary_type_hi,
                           const amrex::Array4<const amrex::Real>& carrier_fields,
                           const int i, const int j, const int k) noexcept
{
    const FaceBoundaryType kind = minus_face_flag ? boundary_type_lo : boundary_type_hi;
    const amrex::Real sign = kind == FaceBoundaryType::DirichletIfInflow
                                 ? carrier_fields(i, j, k, 0) : amrex::Real(0.0);
    return FaceAllowsFlux(kind, minus_face_flag, sign);
}

}

#endif
