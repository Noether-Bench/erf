#ifndef ATMSIM_ADVECTION_SRC_FOR_SCALARS_H_
#define ATMSIM_ADVECTION_SRC_FOR_SCALARS_H_

#include <AMReX.H>

#include <AtmSim_IndexMap.H>
#include <AtmSim_Interpolation.H>

template<typename Scheme_H, typename Scheme_V, bool ValueOnlyFlux = false>
inline void
MakeScalarFluxesWithPolicy (
    const amrex::Box& bx,
    const amrex::Array4<const amrex::Real>& scalar,
    const int advected_comp,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
    const int flux_evaluator,
    const amrex::Array4<const amrex::Real>& mean_xmom,
    const amrex::Array4<const amrex::Real>& mean_ymom,
    const amrex::Array4<const amrex::Real>& mean_zmom,
    const amrex::Array4<const amrex::Real>& upwind_x,
    const amrex::Array4<const amrex::Real>& upwind_y,
    const amrex::Array4<const amrex::Real>& upwind_z,
    const amrex::Real horiz_upwind_frac,
    const amrex::Real vert_upwind_frac)
{
    Scheme_H horiz_scheme(scalar, horiz_upwind_frac);
    Scheme_V vert_scheme(scalar, vert_upwind_frac);

    const amrex::Box xbx = amrex::surroundingNodes(bx,0);
    const amrex::Box ybx = amrex::surroundingNodes(bx,1);
    const amrex::Box zbx = amrex::surroundingNodes(bx,2);

    amrex::ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        amrex::Real face_value_x(zero);
        horiz_scheme.ReconstructInX(i,j,k,advected_comp,face_value_x,upwind_x(i,j,k));
        face_flux_arr[0](i,j,k,flux_evaluator) = ValueOnlyFlux ? face_value_x : mean_xmom(i,j,k) * face_value_x;
    });
    amrex::ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        amrex::Real face_value_y(zero);
        horiz_scheme.ReconstructInY(i,j,k,advected_comp,face_value_y,upwind_y(i,j,k));
        face_flux_arr[1](i,j,k,flux_evaluator) = ValueOnlyFlux ? face_value_y : mean_ymom(i,j,k) * face_value_y;
    });
    amrex::ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        amrex::Real face_value_z(zero);
        vert_scheme.ReconstructInZ(i,j,k,advected_comp,face_value_z,upwind_z(i,j,k));
        face_flux_arr[2](i,j,k,flux_evaluator) = ValueOnlyFlux ? face_value_z : mean_zmom(i,j,k) * face_value_z;
    });
}

template<bool ValueOnlyFlux = false>
inline void
MakeCentered2ScalarFluxes (
    const amrex::Box& bx,
    const amrex::Array4<const amrex::Real>& scalar,
    const int advected_comp,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
    const int flux_evaluator,
    const amrex::Array4<const amrex::Real>& mean_xmom,
    const amrex::Array4<const amrex::Real>& mean_ymom,
    const amrex::Array4<const amrex::Real>& mean_zmom)
{
    const amrex::Box xbx = amrex::surroundingNodes(bx,0);
    const amrex::Box ybx = amrex::surroundingNodes(bx,1);
    const amrex::Box zbx = amrex::surroundingNodes(bx,2);

    amrex::ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        const amrex::Real face_avg_value = half_value *
            (scalar(i,j,k,advected_comp) + scalar(i-1,j,k,advected_comp));
        face_flux_arr[0](i,j,k,flux_evaluator) = ValueOnlyFlux ? face_avg_value : mean_xmom(i,j,k) * face_avg_value;
    });
    amrex::ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        const amrex::Real face_avg_value = half_value *
            (scalar(i,j,k,advected_comp) + scalar(i,j-1,k,advected_comp));
        face_flux_arr[1](i,j,k,flux_evaluator) = ValueOnlyFlux ? face_avg_value : mean_ymom(i,j,k) * face_avg_value;
    });
    amrex::ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        const amrex::Real face_avg_value = half_value *
            (scalar(i,j,k,advected_comp) + scalar(i,j,k-1,advected_comp));
        face_flux_arr[2](i,j,k,flux_evaluator) = ValueOnlyFlux ? face_avg_value : mean_zmom(i,j,k) * face_avg_value;
    });
}

struct ScalarFluxScheme
{
    AdvectionMethod horiz_transport_kind;
    AdvectionMethod vert_transport_kind;
    amrex::Real horiz_upwind_frac;
    amrex::Real vert_upwind_frac;
};

template<typename Scheme_H, bool ValueOnlyFlux = false>
inline void
MakeScalarVertFluxes (
    const amrex::Box& bx,
    const amrex::Array4<const amrex::Real>& scalar,
    const int advected_comp,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
    const int flux_evaluator,
    const amrex::Array4<const amrex::Real>& mean_xmom,
    const amrex::Array4<const amrex::Real>& mean_ymom,
    const amrex::Array4<const amrex::Real>& mean_zmom,
    const amrex::Array4<const amrex::Real>& upwind_x,
    const amrex::Array4<const amrex::Real>& upwind_y,
    const amrex::Array4<const amrex::Real>& upwind_z,
    const ScalarFluxScheme& scheme)
{
    switch (scheme.vert_transport_kind) {
    case AdvectionMethod::Symmetric_2nd:
        MakeScalarFluxesWithPolicy<Scheme_H,CENTRAL2,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Upwind_Order3:
        MakeScalarFluxesWithPolicy<Scheme_H,BIASED3,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Upwind_Order3_SemiLag:
        MakeScalarFluxesWithPolicy<Scheme_H,BIASED3SL,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Central_Order4:
        MakeScalarFluxesWithPolicy<Scheme_H,CENTRAL4,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Upwind_Quintic:
        MakeScalarFluxesWithPolicy<Scheme_H,BIASED5,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Symmetric_6th:
        MakeScalarFluxesWithPolicy<Scheme_H,CENTRAL6,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    default:
        amrex::Abort("Unknown or unsupported vertical advection scheme!");
    }
}

template<bool ValueOnlyFlux>
inline void
MakeScalarFluxesImpl (
    const amrex::Box& bx,
    const amrex::Array4<const amrex::Real>& scalar,
    const int advected_comp,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
    const int flux_evaluator,
    const amrex::Array4<const amrex::Real>& mean_xmom,
    const amrex::Array4<const amrex::Real>& mean_ymom,
    const amrex::Array4<const amrex::Real>& mean_zmom,
    const amrex::Array4<const amrex::Real>& upwind_x,
    const amrex::Array4<const amrex::Real>& upwind_y,
    const amrex::Array4<const amrex::Real>& upwind_z,
    const ScalarFluxScheme& scheme)
{
    if (scheme.horiz_transport_kind == AdvectionMethod::Symmetric_2nd &&
        scheme.vert_transport_kind == AdvectionMethod::Symmetric_2nd) {
        MakeCentered2ScalarFluxes<ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom);
        return;
    }

    switch (scheme.horiz_transport_kind) {
    case AdvectionMethod::Symmetric_2nd:
        MakeScalarVertFluxes<CENTRAL2,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z, scheme);
        break;
    case AdvectionMethod::Upwind_Order3:
        MakeScalarVertFluxes<BIASED3,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z, scheme);
        break;
    case AdvectionMethod::Upwind_Order3_SemiLag:
        MakeScalarVertFluxes<BIASED3SL,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z, scheme);
        break;
    case AdvectionMethod::Central_Order4:
        MakeScalarVertFluxes<CENTRAL4,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z, scheme);
        break;
    case AdvectionMethod::Upwind_Quintic:
        MakeScalarVertFluxes<BIASED5,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z, scheme);
        break;
    case AdvectionMethod::Symmetric_6th:
        MakeScalarVertFluxes<CENTRAL6,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z, scheme);
        break;
    case AdvectionMethod::Weno_Order3:
        MakeScalarFluxesWithPolicy<NONOSCIL3,NONOSCIL3,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Nonosc_5:
        MakeScalarFluxesWithPolicy<NONOSCIL5,NONOSCIL5,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Nonosc_7:
        MakeScalarFluxesWithPolicy<NONOSCIL7,NONOSCIL7,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Weno_Order3Z:
        MakeScalarFluxesWithPolicy<NONOSCIL_Z3,NONOSCIL_Z3,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Weno_Order3Mapped:
        MakeScalarFluxesWithPolicy<NONOSCIL_MZQ3,NONOSCIL_MZQ3,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Nonosc_5Z:
        MakeScalarFluxesWithPolicy<NONOSCIL_Z5,NONOSCIL_Z5,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    case AdvectionMethod::Nonosc_7Z:
        MakeScalarFluxesWithPolicy<NONOSCIL_Z7,NONOSCIL_Z7,ValueOnlyFlux>(
            bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
            mean_xmom, mean_ymom, mean_zmom, upwind_x, upwind_y, upwind_z,
            scheme.horiz_upwind_frac, scheme.vert_upwind_frac);
        break;
    default:
        amrex::Abort("Unknown horizontal advection scheme!");
    }
}

inline void
MakeScalarFluxes (
    const amrex::Box& bx,
    const amrex::Array4<const amrex::Real>& scalar,
    const int advected_comp,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
    const int flux_evaluator,
    const amrex::Array4<const amrex::Real>& mean_xmom,
    const amrex::Array4<const amrex::Real>& mean_ymom,
    const amrex::Array4<const amrex::Real>& mean_zmom,
    const AdvectionMethod horiz_transport_kind,
    const AdvectionMethod vert_transport_kind,
    const amrex::Real horiz_upwind_frac,
    const amrex::Real vert_upwind_frac)
{
    MakeScalarFluxesImpl<false>(bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
                                          mean_xmom, mean_ymom, mean_zmom,
                                          mean_xmom, mean_ymom, mean_zmom,
                                          {horiz_transport_kind, vert_transport_kind,
                                           horiz_upwind_frac, vert_upwind_frac});
}

inline void
MakeScalarFluxes (
    const amrex::Box& bx,
    const amrex::Array4<const amrex::Real>& scalar,
    const int advected_comp,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
    const int flux_evaluator,
    const amrex::Array4<const amrex::Real>& mean_xmom,
    const amrex::Array4<const amrex::Real>& mean_ymom,
    const amrex::Array4<const amrex::Real>& mean_zmom,
    const amrex::Array4<const amrex::Real>& upwind_x,
    const amrex::Array4<const amrex::Real>& upwind_y,
    const amrex::Array4<const amrex::Real>& upwind_z,
    const AdvectionMethod horiz_transport_kind,
    const AdvectionMethod vert_transport_kind,
    const amrex::Real horiz_upwind_frac,
    const amrex::Real vert_upwind_frac)
{
    MakeScalarFluxesImpl<false>(bx, scalar, advected_comp, face_flux_arr, flux_evaluator,
                                          mean_xmom, mean_ymom, mean_zmom,
                                          upwind_x, upwind_y, upwind_z,
                                          {horiz_transport_kind, vert_transport_kind,
                                           horiz_upwind_frac, vert_upwind_frac});
}

inline void
MakeScalarFaceFields (
    const amrex::Box& bx,
    const amrex::Array4<const amrex::Real>& scalar,
    const int advected_comp,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_fields,
    const int face_slot,
    const amrex::Array4<const amrex::Real>& xflux,
    const amrex::Array4<const amrex::Real>& yflux,
    const amrex::Array4<const amrex::Real>& zflux,
    const AdvectionMethod horiz_transport_kind,
    const AdvectionMethod vert_transport_kind,
    const amrex::Real horiz_upwind_frac,
    const amrex::Real vert_upwind_frac)
{
    MakeScalarFluxesImpl<true>(bx, scalar, advected_comp, face_fields, face_slot,
                                         xflux, yflux, zflux,
                                         xflux, yflux, zflux,
                                         {horiz_transport_kind, vert_transport_kind,
                                          horiz_upwind_frac, vert_upwind_frac});

}

inline void
ApplyFluxDivergence (
    const amrex::Box& bx,
    const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
    const int flux_evaluator,
    const amrex::Array4<amrex::Real>& rhs,
    const int rhs_comp,
    const amrex::Array4<const amrex::Real>& detJ,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
    const amrex::Array4<const amrex::Real>& mf_scale_x,
    const amrex::Array4<const amrex::Real>& mf_scale_y)
{
    const auto dxInv = reciprocalSpacing[0];
    const auto invSpacingY = reciprocalSpacing[1];
    const auto invSpacingZ = reciprocalSpacing[2];

    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (detJ(i,j,k) > zero) {
            const amrex::Real recip_metric = one / detJ(i,j,k);
            const amrex::Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);
            rhs(i,j,k,rhs_comp) = - recip_metric * map_area_factor * (
                (face_flux_arr[0](i+1,j,k,flux_evaluator) - face_flux_arr[0](i,j,k,flux_evaluator)) * dxInv +
                (face_flux_arr[1](i,j+1,k,flux_evaluator) - face_flux_arr[1](i,j,k,flux_evaluator)) * invSpacingY +
                (face_flux_arr[2](i,j,k+1,flux_evaluator) - face_flux_arr[2](i,j,k,flux_evaluator)) * invSpacingZ);
        } else {
            rhs(i,j,k,rhs_comp) = zero;
        }
    });
}

#endif
