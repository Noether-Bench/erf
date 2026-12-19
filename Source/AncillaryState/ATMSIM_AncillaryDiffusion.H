#ifndef ATMSIM_ANCILLARY_DIFFUSION_H_
#define ATMSIM_ANCILLARY_DIFFUSION_H_

#include "ATMSIM_AncillaryDiffusionFace.H"
#include "ATMSIM_AuxiliaryMappedTransport.H"
#include "ATMSIM_ScalarDiffusion.H"

#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>

#include <array>
#include <string>
#include <vector>

namespace atmsim_ancillary {

struct FaceConductanceTag {};

using FaceConductanceField = StaggeredFaceField<FaceConductanceTag>;

enum class DiffusionGrid { UniformSpacing, GradedSpacing, VaryingSpacing };

struct DiffusionMetricFields
{
    DiffusionGrid mesh{DiffusionGrid::UniformSpacing};
    const amrex::MultiFab* mapfac_ux{nullptr};
    const amrex::MultiFab* mf_u_yface{nullptr};
    const amrex::MultiFab* mf_v_xface{nullptr};
    const amrex::MultiFab* mapfac_vy{nullptr};
    const amrex::MultiFab* mf_scale_x{nullptr};
    const amrex::MultiFab* mf_scale_y{nullptr};
    const amrex::MultiFab* ax{nullptr};
    const amrex::MultiFab* ay{nullptr};
    const amrex::Real* stretch_dz_ptr{nullptr};
    const amrex::MultiFab* z_node_heights{nullptr};
};

struct DiffusionCoefficientSet
{
    ScalarDiffusionDiffusivities horizontal;
    ScalarDiffusionDiffusivities vertical;
    ScalarDiffusionCoefficientSwitches mode;
};

bool MakeDiffusionConductance (
    FaceConductanceField& face_transfer_coef,
    const amrex::Geometry& geom,
    const DiffusionMetricFields& metrics,
    const DiffusionCoefficientSet& coefficients,
    const amrex::MultiFab& density,
    int density_index,
    const amrex::MultiFab* turbulent_diffusivity,
    std::string& diagnostic);

struct DiffusionBoundarySpec
{
    std::array<FaceBoundaryType, 2 * AMREX_SPACEDIM> kind{};
    std::array<const amrex::MultiFab*, AMREX_SPACEDIM> carrier_fields{};
};

bool MakeDiffusionConductance (
    FaceConductanceField& face_transfer_coef,
    const amrex::Geometry& geom,
    const DiffusionMetricFields& metrics,
    const DiffusionCoefficientSet& coefficients,
    const amrex::MultiFab& density,
    int density_index,
    const amrex::MultiFab* turbulent_diffusivity,
    const DiffusionBoundarySpec& boundary,
    std::string& diagnostic);

bool MakeLowOrderDiffusionRate (
    FaceFluxRate& rate,
    const FaceConductanceField& face_transfer_coef,
    const amrex::Geometry& geom,
    const amrex::MultiFab& intensive,
    const std::vector<int>& components,
    std::string& diagnostic);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
CombinedOutflowDemandRate (const amrex::Real fx_hi,
                                  const amrex::Real fx_lo,
                                  const amrex::Real fy_hi,
                                  const amrex::Real fy_lo,
                                  const amrex::Real fz_hi,
                                  const amrex::Real fz_lo,
                                  const amrex::Real cond_x_hi,
                                  const amrex::Real cond_x_lo,
                                  const amrex::Real cond_y_hi,
                                  const amrex::Real cond_y_lo,
                                  const amrex::Real cond_z_hi,
                                  const amrex::Real cond_z_lo,
                                  const amrex::Real measure,
                                  const amrex::Real density,
                                  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size) noexcept
{
    const amrex::Real exchange = (cond_x_hi + cond_x_lo) * inv_cell_size[0] +
                                 (cond_y_hi + cond_y_lo) * inv_cell_size[1] +
                                 (cond_z_hi + cond_z_lo) * inv_cell_size[2];
    return OutflowDemandRate(fx_hi, fx_lo, fy_hi, fy_lo, fz_hi, fz_lo,
                                    measure, density, inv_cell_size) +
           exchange / (measure * density);
}

bool ComputeMaxCombinedOutflowRate (
    const FaceFluxRate& carrier_fields,
    const FaceConductanceField& face_transfer_coef,
    const amrex::MultiFab& measure,
    const amrex::MultiFab& conserved,
    int density_index,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
    amrex::Real& peak_rate,
    std::string& diagnostic);

}

#endif
