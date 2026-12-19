#ifndef ATMSIM_SBM_ADVECTION_BOUNDARY_H_
#define ATMSIM_SBM_ADVECTION_BOUNDARY_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace atmsim_sbm {

enum class AdvectionFaceCondition : int {
    Periodic,
    SolidWall,
    OpenOutflow,
    ImposedInflow
};

enum class AdvectionFaceTreatment : int {
    WrapSharedFace,
    NoNormalFlux,
    UpwindDonor,
    SuppliedSpectralInflow,
    DenyInwardOutflow,
    DenyNoSpectralInflow,
    DenyPartialSpectrumGroup
};

struct AdvectionFaceContext {
    AdvectionFaceCondition kind{AdvectionFaceCondition::Periodic};
    amrex::Real egress_carrier{amrex::Real(0.0)};
    bool supplied_spectral_state_present{false};
    bool supplied_spectral_group_complete{false};
    bool wide_stencil_available{false};
};

struct AdvectionFaceResolution {
    AdvectionFaceTreatment action{AdvectionFaceTreatment::NoNormalFlux};
    bool use_upwind_donor{false};
    bool use_supplied_spectral_state{false};
    bool use_wide_stencil_candidate{false};

    [[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr bool accepted () const noexcept
    {
        return action != AdvectionFaceTreatment::DenyInwardOutflow &&
               action != AdvectionFaceTreatment::DenyNoSpectralInflow &&
               action != AdvectionFaceTreatment::DenyPartialSpectrumGroup;
    }
};

[[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr AdvectionFaceResolution
resolve_advection_face (const AdvectionFaceContext& input) noexcept
{
    using Action = AdvectionFaceTreatment;
    if (input.kind == AdvectionFaceCondition::Periodic) {
        return {Action::WrapSharedFace, false, false, true};
    }
    if (input.kind == AdvectionFaceCondition::SolidWall ||
        input.egress_carrier == amrex::Real(0.0)) {
        return {Action::NoNormalFlux, false, false, false};
    }

    if (input.egress_carrier > amrex::Real(0.0)) {
        return {Action::UpwindDonor, true, false,
                input.wide_stencil_available};
    }

    if (input.kind == AdvectionFaceCondition::OpenOutflow) {
        return {Action::DenyInwardOutflow, false, false, false};
    }

    if (!input.supplied_spectral_state_present) {
        return {Action::DenyNoSpectralInflow, false, false, false};
    }
    if (!input.supplied_spectral_group_complete) {
        return {Action::DenyPartialSpectrumGroup, false, false, false};
    }
    return {Action::SuppliedSpectralInflow, false, true,
            input.wide_stencil_available};
}

}

#endif
