#ifndef ATMSIM_FIFTHORDERDIFFUSION_H_
#define ATMSIM_FIFTHORDERDIFFUSION_H_

#include <AMReX.H>
#include <AtmSim_StateData.H>
#include <AMReX_MultiFab.H>

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
calc_five_point_interp (const amrex::Real& stencil_p2,
                        const amrex::Real& stencil_p1,
                        const amrex::Real& dn,
                        const amrex::Real& stencil_m1,
                        const amrex::Real& stencil_m2,
                        const amrex::Real& stencil_m3)
{
    amrex::Real interp = amrex::Real(10.) * (dn   - stencil_m1)
                        - amrex::Real(5.) * (stencil_p1 - stencil_m2)
                             + (stencil_p2 - stencil_m3);
    return interp;
}

void FifthOrderDiffusion_Scal (const amrex::Box& bx,
                              const int start_comp,
                              const int num_comp,
                              const double dt,
                              const amrex::Real numeric_mixing_coeff,
                              const amrex::Array4<const amrex::Real>& primvar_src,
                              const amrex::Array4<const amrex::Real>& cell_values,
                              const amrex::Array4<      amrex::Real>& rhs,
                              const amrex::Array4<const amrex::Real>& mfx,
                              const amrex::Array4<const amrex::Real>& mfy);

void FifthOrderDiffusion_Xmom (const amrex::Box& bx,
                              const double dt,
                              const amrex::Real numeric_mixing_coeff,
                              const amrex::Array4<const amrex::Real>& primvar_src,
                              const amrex::Array4<const amrex::Real>& cell_values,
                              const amrex::Array4<      amrex::Real>& rhs,
                              const amrex::Array4<const amrex::Real>& mfx,
                              const amrex::Array4<const amrex::Real>& mfy);

void FifthOrderDiffusion_Ymom (const amrex::Box& bx,
                              const double dt,
                              const amrex::Real numeric_mixing_coeff,
                              const amrex::Array4<const amrex::Real>& primvar_src,
                              const amrex::Array4<const amrex::Real>& cell_values,
                              const amrex::Array4<      amrex::Real>& rhs,
                              const amrex::Array4<const amrex::Real>& mfx,
                              const amrex::Array4<const amrex::Real>& mfy);
#endif
