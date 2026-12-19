#ifndef ATMSIM_SCALAR_DIFFUSION_H_
#define ATMSIM_SCALAR_DIFFUSION_H_

#include <type_traits>

#include "AMReX_BCRec.H"
#include "AMReX_Box.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_Gpu.H"
#include "AtmSim_DiffStruct.H"
#include "AtmSim_NumConst.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_TerrainStressCoeffs.H"

struct ScalarDiffusionDiffusivities
{
  amrex::Real base_diffusivity = amrex::Real(0.0);
  int eddy_horiz_index = 0;
  int eddy_vertical_comp = 0;
};

static_assert(std::is_trivially_copyable_v<ScalarDiffusionDiffusivities>);

struct ScalarDiffusionStateViews
{
  amrex::Array4<const amrex::Real> scalar;
  int advected_comp = 0;
  amrex::Array4<const amrex::Real> density;
  int density_comp = 0;
  amrex::Array4<const amrex::Real> visc_turb;
  amrex::Array4<amrex::Real> xflux;
  amrex::Array4<amrex::Real> yflux;
  amrex::Array4<amrex::Real> zflux;
  int flux_evaluator = 0;
  amrex::Array4<amrex::Real> rhs;
  int rhs_comp = 0;
};

struct ScalarDiffusionCoefficientSwitches
{
  bool diffusivity_is_kinematic = false;
  bool include_eddy = false;
};

struct ScalarDiffusionFixedFluxes
{
  bool fixed_x_on_lateral = false;
  bool fixed_y_on_lateral = false;
  bool fixed_z_on_lateral = false;
  bool fixed_x_on_zlo = false;
  bool fixed_y_on_zlo = false;
  amrex::Array4<const amrex::Real> x;
  amrex::Array4<const amrex::Real> y;
  amrex::Array4<const amrex::Real> z;
  int x_fixed_comp = 0;
  int y_fixed_comp = 0;
  int z_fixed_comp = 0;
};

struct ScalarDiffusionRawFluxRecorder
{
  bool enabled = false;
  bool record_on_surface = false;
  amrex::Array4<amrex::Real> z;
  int z_fixed_comp = 0;
};

struct ScalarDiffusionBoundaryFaces
{
  bool xlo = false;
  bool xhi = false;
  bool ylo = false;
  bool yhi = false;
  bool zlo = false;
  bool zhi = false;
};

struct ScalarDiffusionFluxOptions
{
  ScalarDiffusionDiffusivities coefficients;
  ScalarDiffusionCoefficientSwitches coefficient_switches;
  ScalarDiffusionFixedFluxes prescribed;
  ScalarDiffusionRawFluxRecorder diagnostic;
  ScalarDiffusionBoundaryFaces surface;
};

static_assert(std::is_trivially_copyable_v<ScalarDiffusionStateViews>);
static_assert(std::is_trivially_copyable_v<ScalarDiffusionFluxOptions>);

template <bool ScaleMolByDensity, bool IncludeTurbulence>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarFaceCoefficient (
  const amrex::Array4<const amrex::Real>& rho,
  const int density_comp,
  const amrex::Array4<const amrex::Real>& visc_turb,
  const ScalarDiffusionDiffusivities& coefficients,
  const int i,
  const int j,
  const int k,
  const int di,
  const int dj,
  const int dk,
  const int turbulent_comp) noexcept
{
  amrex::Real coeff = coefficients.base_diffusivity;
  if constexpr (ScaleMolByDensity) {
    coeff *= amrex::Real(0.5) *
             (rho(i, j, k, density_comp) + rho(i - di, j - dj, k - dk, density_comp));
  }
  if constexpr (IncludeTurbulence) {
    coeff += amrex::Real(0.5) * (visc_turb(i, j, k, turbulent_comp) +
                                 visc_turb(i - di, j - dj, k - dk, turbulent_comp));
  }
  return coeff;
}

struct StretchedDiffusionStencilCoeffs
{
  amrex::Real c1, c2, c3;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE StretchedDiffusionStencilCoeffs
StretchedDiffusionDirichletCoeffs (
  const amrex::Real dz_adjacent, const amrex::Real dz_second) noexcept
{
  const amrex::Real f = dz_second / dz_adjacent + amrex::Real(2.0);
  const amrex::Real f2 = f * f;
  const amrex::Real c3 = amrex::Real(2.0) / (f - f2);
  return {-(amrex::Real(1.0) - f2) * c3, -f2 * c3, c3};
}

template <int Direction>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
ScalarDiffusionLateralDirFlags (
  const amrex::BCRec& bc,
  const amrex::Array4<const amrex::Real>& vel,
  const int i,
  const int j,
  const int k,
  const amrex::Dim3& dom_lo,
  const amrex::Dim3& dom_hi,
  bool& domain_face_lo,
  bool& domain_face_hi) noexcept
{
  static_assert(Direction == 0 || Direction == 1);
  const int n = Direction == 0 ? i : j;
  const int face_lo = Direction == 0 ? dom_lo.x : dom_lo.y;
  const int face_hi = (Direction == 0 ? dom_hi.x : dom_hi.y) + 1;
  domain_face_lo = false;
  domain_face_hi = false;
  if (n == face_lo) {
    const int type = bc.lo(Direction);
    if (type == AtmSimBCType::ext_dir || type == AtmSimBCType::ext_dir_primitive) {
      domain_face_lo = true;
    } else if (type == AtmSimBCType::ext_dir_flow_aware) {
      AMREX_ASSERT(vel.dataPtr() != nullptr);
      domain_face_lo = vel(i, j, k) >= amrex::Real(0.0);
    }
  } else if (n == face_hi) {
    const int type = bc.hi(Direction);
    if (type == AtmSimBCType::ext_dir || type == AtmSimBCType::ext_dir_primitive) {
      domain_face_hi = true;
    } else if (type == AtmSimBCType::ext_dir_flow_aware) {
      AMREX_ASSERT(vel.dataPtr() != nullptr);
      domain_face_hi = vel(i, j, k) <= amrex::Real(0.0);
    }
  }
}

template <int Direction>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarDiffusionNeighborDiff (
  const amrex::Array4<const amrex::Real>& scalar,
  const int advected_comp,
  const int i,
  const int j,
  const int k,
  const bool lo_is_dirichlet,
  const bool hi_is_dirichlet) noexcept
{
  static_assert(Direction == 0 || Direction == 1);
  constexpr int di = Direction == 0 ? 1 : 0;
  constexpr int dj = Direction == 1 ? 1 : 0;
  if (lo_is_dirichlet) {
    return -(amrex::Real(8.0) / amrex::Real(3.0)) *
             scalar(i - di, j - dj, k, advected_comp) +
           amrex::Real(3.0) * scalar(i, j, k, advected_comp) -
           (amrex::Real(1.0) / amrex::Real(3.0)) *
             scalar(i + di, j + dj, k, advected_comp);
  }
  if (hi_is_dirichlet) {
    return
      (amrex::Real(8.0) / amrex::Real(3.0)) * scalar(i, j, k, advected_comp) -
      amrex::Real(3.0) * scalar(i - di, j - dj, k, advected_comp) +
      (amrex::Real(1.0) / amrex::Real(3.0)) *
        scalar(i - 2 * di, j - 2 * dj, k, advected_comp);
  }
  return scalar(i, j, k, advected_comp) - scalar(i - di, j - dj, k, advected_comp);
}

template <int Direction>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarDiffusionFaceFlux_N (
  const amrex::Array4<const amrex::Real>& scalar,
  const int advected_comp,
  const int i,
  const int j,
  const int k,
  const amrex::Real coeff,
  const amrex::Real inv_mesh_step,
  const amrex::Real metric_numer,
  const amrex::Real metric_denom,
  const bool lo_is_dirichlet,
  const bool hi_is_dirichlet) noexcept
{
  static_assert(Direction >= 0 && Direction < 3);
  amrex::Real grad;
  if constexpr (Direction == 0 || Direction == 1) {
    grad = ScalarDiffusionNeighborDiff<Direction>(
      scalar, advected_comp, i, j, k, lo_is_dirichlet, hi_is_dirichlet);
  } else {
    if (lo_is_dirichlet) {
      grad = -(amrex::Real(8.0) / amrex::Real(3.0)) *
               scalar(i, j, k - 1, advected_comp) +
             amrex::Real(3.0) * scalar(i, j, k, advected_comp) -
             (amrex::Real(1.0) / amrex::Real(3.0)) *
               scalar(i, j, k + 1, advected_comp);
    } else if (hi_is_dirichlet) {
      grad =
        (amrex::Real(8.0) / amrex::Real(3.0)) * scalar(i, j, k, advected_comp) -
        amrex::Real(3.0) * scalar(i, j, k - 1, advected_comp) +
        (amrex::Real(1.0) / amrex::Real(3.0)) *
          scalar(i, j, k - 2, advected_comp);
    } else {
      grad = scalar(i, j, k, advected_comp) - scalar(i, j, k - 1, advected_comp);
    }
  }
  if constexpr (Direction == 2) {
    return -coeff * grad * inv_mesh_step;
  } else {
    return -coeff * grad * inv_mesh_step * metric_numer / metric_denom;
  }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
StretchedScalarDerivative (
  const amrex::Array4<const amrex::Real>& scalar,
  const int advected_comp,
  const int i,
  const int j,
  const int k,
  const amrex::Real* dz,
  const int klo,
  const int khi,
  const bool lo_is_dirichlet,
  const bool hi_is_dirichlet,
  const bool wraps_z = false) noexcept
{
  if (lo_is_dirichlet) {
    const auto w = StretchedDiffusionDirichletCoeffs(dz[k], dz[k + 1]);
    return (amrex::Real(1.0) / dz[k]) *
           (w.c1 * scalar(i, j, k - 1, advected_comp) +
            w.c2 * scalar(i, j, k, advected_comp) +
            w.c3 * scalar(i, j, k + 1, advected_comp));
  }
  if (hi_is_dirichlet) {
    const auto w = StretchedDiffusionDirichletCoeffs(dz[k - 1], dz[k - 2]);
    return (amrex::Real(1.0) / dz[k - 1]) *
           (-(
             w.c1 * scalar(i, j, k, advected_comp) +
             w.c2 * scalar(i, j, k - 1, advected_comp) +
             w.c3 * scalar(i, j, k - 2, advected_comp)));
  }
  const amrex::Real inv = (k == klo)
                            ? (wraps_z ? amrex::Real(2.0) / (dz[klo] + dz[khi])
                                          : amrex::Real(1.0) / dz[k])
                          : (k == khi + 1)
                            ? (wraps_z ? amrex::Real(2.0) / (dz[klo] + dz[khi])
                                          : amrex::Real(1.0) / dz[k - 1])
                            : amrex::Real(2.0) / (dz[k] + dz[k - 1]);
  return inv *
         (scalar(i, j, k, advected_comp) - scalar(i, j, k - 1, advected_comp));
}

template <int Direction>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarDiffusionFaceFlux_S_Horizontal (
  const amrex::Array4<const amrex::Real>& scalar,
  const int advected_comp,
  const int i,
  const int j,
  const int k,
  const amrex::Real coeff,
  const amrex::Real inv_mesh_step,
  const amrex::Real face_metric,
  const bool lo_is_dirichlet,
  const bool hi_is_dirichlet) noexcept
{
  static_assert(Direction == 0 || Direction == 1);
  const amrex::Real delta = ScalarDiffusionNeighborDiff<Direction>(
    scalar, advected_comp, i, j, k, lo_is_dirichlet, hi_is_dirichlet);
  const amrex::Real gradient = inv_mesh_step * delta;
  return -coeff * face_metric * gradient;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarDiffusionFaceFlux_Tx (
  const amrex::Real coeff,
  const amrex::Real face_metric,
  const amrex::Real grad_mapped_x,
  const amrex::Real h_xi,
  const amrex::Real grad_z) noexcept
{
  return -coeff * face_metric * (grad_mapped_x - h_xi * grad_z);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarDiffusionFaceFlux_Ty (
  const amrex::Real coeff,
  const amrex::Real face_metric,
  const amrex::Real grad_mapped_y,
  const amrex::Real h_eta,
  const amrex::Real grad_z) noexcept
{
  return -coeff * face_metric * (grad_mapped_y - h_eta * grad_z);
}

template <int Direction>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainFaceHeightSpacingRecip (
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const int i,
  const int j,
  const int k) noexcept
{
  static_assert(Direction == 0 || Direction == 1);
  constexpr int di = Direction == 1 ? 1 : 0;
  constexpr int dj = Direction == 0 ? 1 : 0;
  const auto z_face = [&] (const int kk) {
    return amrex::Real(0.25) *
           (z_node_heights(i, j, kk) + z_node_heights(i + di, j + dj, kk) +
            z_node_heights(i, j, kk + 1) + z_node_heights(i + di, j + dj, kk + 1));
  };
  return amrex::Real(1.0) / (z_face(k + 1) - z_face(k - 1));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainScalarDiffusionXFaceFlux (
  const amrex::Array4<const amrex::Real>& scalar,
  const int advected_comp,
  const amrex::Real coeff,
  const int i,
  const int j,
  const int k,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& z_cc_field,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const bool lo_is_dirichlet,
  const bool hi_is_dirichlet) noexcept
{
  const amrex::Real h_xi = Evaluate_Metric_xi_AtIface(i, j, k, reciprocalSpacing, z_node_heights);
  const amrex::Real inv_dz_hi =
    amrex::Real(1.0) / (z_cc_field(i, j, k + 1) - z_cc_field(i, j, k - 1));
  const amrex::Real inv_dz_lo =
    amrex::Real(1.0) / (z_cc_field(i - 1, j, k + 1) - z_cc_field(i - 1, j, k - 1));
  amrex::Real grad_z;
  if (lo_is_dirichlet) {
    grad_z = (scalar(i - 1, j, k + 1, advected_comp) -
              scalar(i - 1, j, k - 1, advected_comp)) *
             TerrainFaceHeightSpacingRecip<0>(z_node_heights, i, j, k);
  } else if (hi_is_dirichlet) {
    grad_z = (scalar(i, j, k + 1, advected_comp) -
              scalar(i, j, k - 1, advected_comp)) *
             TerrainFaceHeightSpacingRecip<0>(z_node_heights, i, j, k);
  } else {
    grad_z =
      amrex::Real(0.5) * (scalar(i, j, k + 1, advected_comp) * inv_dz_hi +
                          scalar(i - 1, j, k + 1, advected_comp) * inv_dz_lo -
                          scalar(i, j, k - 1, advected_comp) * inv_dz_hi -
                          scalar(i - 1, j, k - 1, advected_comp) * inv_dz_lo);
  }
  const amrex::Real grad_mapped_x =
    reciprocalSpacing[0] * ScalarDiffusionNeighborDiff<0>(
      scalar, advected_comp, i, j, k, lo_is_dirichlet, hi_is_dirichlet);
  return ScalarDiffusionFaceFlux_Tx(coeff, mapfac_ux(i, j, 0), grad_mapped_x, h_xi, grad_z);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainScalarDiffusionYFaceFlux (
  const amrex::Array4<const amrex::Real>& scalar,
  const int advected_comp,
  const amrex::Real coeff,
  const int i,
  const int j,
  const int k,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& z_cc_field,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const bool lo_is_dirichlet,
  const bool hi_is_dirichlet) noexcept
{
  const amrex::Real h_eta = Evaluate_Metric_eta_AtJface(i, j, k, reciprocalSpacing, z_node_heights);
  const amrex::Real inv_dz_hi =
    amrex::Real(1.0) / (z_cc_field(i, j, k + 1) - z_cc_field(i, j, k - 1));
  const amrex::Real inv_dz_lo =
    amrex::Real(1.0) / (z_cc_field(i, j - 1, k + 1) - z_cc_field(i, j - 1, k - 1));
  amrex::Real grad_z;
  if (lo_is_dirichlet) {
    grad_z = (scalar(i, j - 1, k + 1, advected_comp) -
              scalar(i, j - 1, k - 1, advected_comp)) *
             TerrainFaceHeightSpacingRecip<1>(z_node_heights, i, j, k);
  } else if (hi_is_dirichlet) {
    grad_z = (scalar(i, j, k + 1, advected_comp) -
              scalar(i, j, k - 1, advected_comp)) *
             TerrainFaceHeightSpacingRecip<1>(z_node_heights, i, j, k);
  } else {
    grad_z =
      amrex::Real(0.5) * (scalar(i, j, k + 1, advected_comp) * inv_dz_hi +
                          scalar(i, j - 1, k + 1, advected_comp) * inv_dz_lo -
                          scalar(i, j, k - 1, advected_comp) * inv_dz_hi -
                          scalar(i, j - 1, k - 1, advected_comp) * inv_dz_lo);
  }
  const amrex::Real grad_mapped_y =
    reciprocalSpacing[1] * ScalarDiffusionNeighborDiff<1>(
      scalar, advected_comp, i, j, k, lo_is_dirichlet, hi_is_dirichlet);
  return ScalarDiffusionFaceFlux_Ty(coeff, mapfac_vy(i, j, 0), grad_mapped_y, h_eta, grad_z);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainScalarDiffusionZFaceFlux (
  const amrex::Array4<const amrex::Real>& scalar,
  const int advected_comp,
  const amrex::Real coeff,
  const int i,
  const int j,
  const int face_zlevel,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const bool lo_is_dirichlet,
  const bool hi_is_dirichlet) noexcept
{
  amrex::Real grad_z;
  if (lo_is_dirichlet) {
    const amrex::Real zm = Compute_Height_OnFace(i, j, face_zlevel + 1, z_node_heights);
    const amrex::Real dz0 = zm - Compute_Height_OnFace(i, j, face_zlevel, z_node_heights);
    const amrex::Real dz1 = Compute_Height_OnFace(i, j, face_zlevel + 2, z_node_heights) - zm;
    const amrex::Real inv_dz_below = amrex::Real(1.0) / dz0;
    const amrex::Real f = dz1 / dz0 + amrex::Real(2.0);
    const amrex::Real f2 = f * f;
    const amrex::Real c3 = amrex::Real(2.0) / (f - f2);
    const amrex::Real c2 = -f2 * c3;
    const amrex::Real c1 = -(amrex::Real(1.0) - f2) * c3;
    grad_z = inv_dz_below * (c1 * scalar(i, j, face_zlevel - 1, advected_comp) +
                     c2 * scalar(i, j, face_zlevel, advected_comp) +
                     c3 * scalar(i, j, face_zlevel + 1, advected_comp));
  } else if (hi_is_dirichlet) {
    const amrex::Real zm = Compute_Height_OnFace(i, j, face_zlevel - 1, z_node_heights);
    const amrex::Real dz0 = Compute_Height_OnFace(i, j, face_zlevel, z_node_heights) - zm;
    const amrex::Real dz1 = zm - Compute_Height_OnFace(i, j, face_zlevel - 2, z_node_heights);
    const amrex::Real inv_dz_below = amrex::Real(1.0) / dz0;
    const amrex::Real f = dz1 / dz0 + amrex::Real(2.0);
    const amrex::Real f2 = f * f;
    const amrex::Real c3 = amrex::Real(2.0) / (f - f2);
    const amrex::Real c2 = -f2 * c3;
    const amrex::Real c1 = -(amrex::Real(1.0) - f2) * c3;
    grad_z = inv_dz_below * (-(
                      c1 * scalar(i, j, face_zlevel, advected_comp) +
                      c2 * scalar(i, j, face_zlevel - 1, advected_comp) +
                      c3 * scalar(i, j, face_zlevel - 2, advected_comp)));
  } else {
    const amrex::Real h_zeta =
      Compute_scale_zeta_AtKface(i, j, face_zlevel, reciprocalSpacing, z_node_heights);
    grad_z = (reciprocalSpacing[2] / h_zeta) * (scalar(i, j, face_zlevel, advected_comp) -
                                          scalar(i, j, face_zlevel - 1, advected_comp));
  }
  return -coeff * grad_z;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainDiffusionCorrectedVerticalFlux (
  const amrex::Real unmapped_zflux,
  const amrex::Real mx,
  const amrex::Real h_xi,
  const amrex::Real mean_xflux,
  const amrex::Real my,
  const amrex::Real h_eta,
  const amrex::Real mean_yflux) noexcept
{
  return unmapped_zflux - h_xi * mx * mean_xflux - h_eta * my * mean_yflux;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainDiffusionMappedXFlux (
  const amrex::Real unmapped_xflux,
  const amrex::Real h_zeta,
  const amrex::Real my) noexcept
{
  return unmapped_xflux * h_zeta / my;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainDiffusionMappedYFlux (
  const amrex::Real unmapped_yflux,
  const amrex::Real h_zeta,
  const amrex::Real mx) noexcept
{
  return unmapped_yflux * h_zeta / mx;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarHorizontalFaceFlux (
  const amrex::Real unscaled_flux,
  const amrex::Real face_area) noexcept
{
  return unscaled_flux * face_area;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarDiffusionScaledVerticalFlux (
  const amrex::Real unscaled_flux,
  const amrex::Real mx,
  const amrex::Real my) noexcept
{
  return unscaled_flux / (mx * my);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainScalarDiffusionCorrectedZFlux (
  const int i,
  const int j,
  const int face_zlevel,
  const amrex::Box& domain,
  const amrex::Array4<const amrex::Real>& unmapped_xflux_arr,
  const amrex::Array4<const amrex::Real>& unmapped_yflux_arr,
  const amrex::Array4<const amrex::Real>& unmapped_zflux_arr,
  const int flux_evaluator,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y) noexcept
{
  const int klo = domain.smallEnd(2);
  const int khi = domain.bigEnd(2) + 1;
  amrex::Real avg_flux_x, avg_flux_y;

  if (face_zlevel == klo) {
    const amrex::Real xlo = half_value * (unmapped_xflux_arr(i, j, klo, flux_evaluator) +
                                    unmapped_xflux_arr(i + 1, j, klo, flux_evaluator));
    const amrex::Real xhi = half_value * (unmapped_xflux_arr(i, j, klo + 1, flux_evaluator) +
                                    unmapped_xflux_arr(i + 1, j, klo + 1, flux_evaluator));
    avg_flux_x = amrex::Real(1.5) * xlo - half_value * xhi;
    const amrex::Real ylo = half_value * (unmapped_yflux_arr(i, j, klo, flux_evaluator) +
                                    unmapped_yflux_arr(i, j + 1, klo, flux_evaluator));
    const amrex::Real yhi = half_value * (unmapped_yflux_arr(i, j, klo + 1, flux_evaluator) +
                                    unmapped_yflux_arr(i, j + 1, klo + 1, flux_evaluator));
    avg_flux_y = amrex::Real(1.5) * ylo - half_value * yhi;
  } else if (face_zlevel == khi) {
    const amrex::Real xlo = half_value * (unmapped_xflux_arr(i, j, khi - 2, flux_evaluator) +
                                    unmapped_xflux_arr(i + 1, j, khi - 2, flux_evaluator));
    const amrex::Real xhi = half_value * (unmapped_xflux_arr(i, j, khi - 1, flux_evaluator) +
                                    unmapped_xflux_arr(i + 1, j, khi - 1, flux_evaluator));
    avg_flux_x = amrex::Real(1.5) * xhi - half_value * xlo;
    const amrex::Real ylo = half_value * (unmapped_yflux_arr(i, j, khi - 2, flux_evaluator) +
                                    unmapped_yflux_arr(i, j + 1, khi - 2, flux_evaluator));
    const amrex::Real yhi = half_value * (unmapped_yflux_arr(i, j, khi - 1, flux_evaluator) +
                                    unmapped_yflux_arr(i, j + 1, khi - 1, flux_evaluator));
    avg_flux_y = amrex::Real(1.5) * yhi - half_value * ylo;
  } else {
    avg_flux_x = fourth * (unmapped_xflux_arr(i, j, face_zlevel, flux_evaluator) +
                     unmapped_xflux_arr(i + 1, j, face_zlevel, flux_evaluator) +
                     unmapped_xflux_arr(i, j, face_zlevel - 1, flux_evaluator) +
                     unmapped_xflux_arr(i + 1, j, face_zlevel - 1, flux_evaluator));
    avg_flux_y = fourth * (unmapped_yflux_arr(i, j, face_zlevel, flux_evaluator) +
                     unmapped_yflux_arr(i, j + 1, face_zlevel, flux_evaluator) +
                     unmapped_yflux_arr(i, j, face_zlevel - 1, flux_evaluator) +
                     unmapped_yflux_arr(i, j + 1, face_zlevel - 1, flux_evaluator));
  }

  const amrex::Real mx = mf_scale_x(i, j, 0);
  const amrex::Real my = mf_scale_y(i, j, 0);
  const amrex::Real h_xi = Compute_scale_xi_AtKface(i, j, face_zlevel, reciprocalSpacing, z_node_heights);
  const amrex::Real h_eta =
    Compute_scale_eta_AtKface(i, j, face_zlevel, reciprocalSpacing, z_node_heights);
  const amrex::Real Gz = TerrainDiffusionCorrectedVerticalFlux(
    unmapped_zflux_arr(i, j, face_zlevel, flux_evaluator), mx, h_xi, avg_flux_x, my, h_eta, avg_flux_y);
  return Gz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainScalarDiffusionMappedZFlux (
  const int i,
  const int j,
  const int face_zlevel,
  const amrex::Box& domain,
  const amrex::Array4<const amrex::Real>& unmapped_xflux_arr,
  const amrex::Array4<const amrex::Real>& unmapped_yflux_arr,
  const amrex::Array4<const amrex::Real>& unmapped_zflux_arr,
  const int flux_evaluator,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const bool omit_transfer = false) noexcept
{
  if (omit_transfer) return amrex::Real(0.0);
  const amrex::Real Gz = TerrainScalarDiffusionCorrectedZFlux(
    i, j, face_zlevel, domain, unmapped_xflux_arr, unmapped_yflux_arr, unmapped_zflux_arr, flux_evaluator, z_node_heights,
    reciprocalSpacing, mf_scale_x, mf_scale_y);
  return ScalarDiffusionScaledVerticalFlux(
    Gz, mf_scale_x(i, j, 0), mf_scale_y(i, j, 0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
ScalarDiffusionMappedDivergence (
  const amrex::Real fx_hi,
  const amrex::Real fx_lo,
  const amrex::Real fy_hi,
  const amrex::Real fy_lo,
  const amrex::Real fz_hi,
  const amrex::Real fz_lo,
  const amrex::Real inv_cell_size,
  const amrex::Real inv_spacing_y,
  const amrex::Real inv_spacing_zeta,
  const amrex::Real mx,
  const amrex::Real my,
  const amrex::Real cell_jacobian_det) noexcept
{
  if (cell_jacobian_det <= amrex::Real(0.0))
    return amrex::Real(0.0);
  const amrex::Real metric_over_det = (mx * my) / cell_jacobian_det;
  return metric_over_det *
         ((fx_hi - fx_lo) * inv_cell_size + (fy_hi - fy_lo) * inv_spacing_y +
          (fz_hi - fz_lo) * inv_spacing_zeta);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
TerrainDiffusionCellDivergence_T (
  const amrex::Real mapped_xflux_hi,
  const amrex::Real mapped_xflux_lo,
  const amrex::Real mapped_yflux_hi,
  const amrex::Real mapped_yflux_lo,
  const amrex::Real vertical_transfer_hi,
  const amrex::Real vertical_transfer_lo,
  const amrex::Real inv_cell_size,
  const amrex::Real inv_spacing_y,
  const amrex::Real inv_stretched_dz,
  const amrex::Real map_area_factor,
  const amrex::Real cell_jacobian_det) noexcept
{
  amrex::Real divergence_total =
    (mapped_xflux_hi - mapped_xflux_lo) * inv_cell_size * map_area_factor +
    (mapped_yflux_hi - mapped_yflux_lo) * inv_spacing_y * map_area_factor +
    (vertical_transfer_hi - vertical_transfer_lo) * inv_stretched_dz;
  divergence_total /= cell_jacobian_det;
  return divergence_total;
}

template <bool ScaleMolByDensity, bool IncludeTurbulence>
inline void
ComputeScalarDiffusionFluxes_N_Impl (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& u,
  const amrex::Array4<const amrex::Real>& v,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const amrex::Array4<const amrex::Real>& mf_u_yface,
  const amrex::Array4<const amrex::Real>& mf_v_xface,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const amrex::BCRec* edge_rec_ptr,
  const int edge_comp)
{
  using namespace amrex;
  const auto dom_lo = lbound(domain);
  const auto dom_hi = ubound(domain);
  const Box xbx = surroundingNodes(bx, 0);
  const Box ybx = surroundingNodes(bx, 1);
  const Box zbx = surroundingNodes(bx, 2);
  const Real inv_cell_size = reciprocalSpacing[0];
  const Real inv_spacing_y = reciprocalSpacing[1];
  const Real inv_stretched_dz = reciprocalSpacing[2];
  const auto coefficients = policy.coefficients;
  const auto prescribed = policy.prescribed;
  const auto diagnostic = policy.diagnostic;
  const auto surface = policy.surface;
  const int advected_comp = field.advected_comp;
  const int density_comp = field.density_comp;
  const int flux_evaluator = field.flux_evaluator;
  const auto scalar = field.scalar;
  const auto density = field.density;
  const auto visc_turb = field.visc_turb;
  const auto xflux = field.xflux;
  const auto yflux = field.yflux;
  const auto zflux = field.zflux;

  ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 1, 0, 0,
      coefficients.eddy_horiz_index);
    bool domain_face_lo, domain_face_hi;
    ScalarDiffusionLateralDirFlags<0>(edge_rec_ptr[edge_comp], u, i, j, k, dom_lo, dom_hi,
                                    domain_face_lo, domain_face_hi);
    const bool on_surface =
      (surface.xlo && i == dom_lo.x) ||
      (surface.xhi && i == dom_hi.x + 1);

    if (domain_face_lo) {
      xflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<0>(
        scalar, advected_comp, i, j, k, coeff, inv_cell_size,
        mapfac_ux(i, j, 0), mf_u_yface(i, j, 0), true, false);
    } else if (domain_face_hi) {
      xflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<0>(
        scalar, advected_comp, i, j, k, coeff, inv_cell_size,
        mapfac_ux(i, j, 0), mf_u_yface(i, j, 0), false, true);
    } else if (on_surface && prescribed.fixed_x_on_lateral) {
      xflux(i, j, k, flux_evaluator) = prescribed.x(i, j, k, prescribed.x_fixed_comp);
    } else {
      xflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<0>(
        scalar, advected_comp, i, j, k, coeff, inv_cell_size,
        mapfac_ux(i, j, 0), mf_u_yface(i, j, 0), false, false);
    }
  });

  ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 0, 1, 0,
      coefficients.eddy_horiz_index);
    bool domain_face_lo, domain_face_hi;
    ScalarDiffusionLateralDirFlags<1>(edge_rec_ptr[edge_comp], v, i, j, k, dom_lo, dom_hi,
                                    domain_face_lo, domain_face_hi);
    const bool on_surface =
      (surface.ylo && j == dom_lo.y) ||
      (surface.yhi && j == dom_hi.y + 1);

    if (domain_face_lo) {
      yflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<1>(
        scalar, advected_comp, i, j, k, coeff, inv_spacing_y,
        mapfac_vy(i, j, 0), mf_v_xface(i, j, 0), true, false);
    } else if (domain_face_hi) {
      yflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<1>(
        scalar, advected_comp, i, j, k, coeff, inv_spacing_y,
        mapfac_vy(i, j, 0), mf_v_xface(i, j, 0), false, true);
    } else if (on_surface && prescribed.fixed_y_on_lateral) {
      yflux(i, j, k, flux_evaluator) = prescribed.y(i, j, k, prescribed.y_fixed_comp);
    } else {
      yflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<1>(
        scalar, advected_comp, i, j, k, coeff, inv_spacing_y,
        mapfac_vy(i, j, 0), mf_v_xface(i, j, 0), false, false);
    }
  });

  ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 0, 0, 1,
      coefficients.eddy_vertical_comp);
    const bool domain_face_lo =
      ((edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir) ||
       (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive)) &&
      k == dom_lo.z;
    const bool domain_face_hi =
      ((edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir) ||
       (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive)) &&
      k == dom_hi.z + 1;
    const bool on_surface =
      (surface.zlo && k == dom_lo.z) ||
      (surface.zhi && k == dom_hi.z + 1);

    if (domain_face_lo) {
      zflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<2>(
        scalar, advected_comp, i, j, k, coeff, inv_stretched_dz, Real(1.0), Real(1.0),
        true, false);
    } else if (domain_face_hi) {
      zflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<2>(
        scalar, advected_comp, i, j, k, coeff, inv_stretched_dz, Real(1.0), Real(1.0),
        false, true);
    } else if (on_surface && prescribed.fixed_z_on_lateral) {
      zflux(i, j, k, flux_evaluator) = prescribed.z(i, j, k, prescribed.z_fixed_comp);
    } else if (on_surface) {
      zflux(i, j, k, flux_evaluator) = Real(0.0);
    } else {
      zflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_N<2>(
        scalar, advected_comp, i, j, k, coeff, inv_stretched_dz, Real(1.0), Real(1.0),
        false, false);
    }

    if (diagnostic.enabled && (diagnostic.record_on_surface || !on_surface)) {
      diagnostic.z(i, j, k, diagnostic.z_fixed_comp) = zflux(i, j, k, flux_evaluator);
    }
  });
}

inline void
ComputeScalarFaceFluxes_N (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& u,
  const amrex::Array4<const amrex::Real>& v,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const amrex::Array4<const amrex::Real>& mf_u_yface,
  const amrex::Array4<const amrex::Real>& mf_v_xface,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const amrex::BCRec* edge_rec_ptr,
  const int edge_comp)
{
  const auto mode = policy.coefficient_switches;
  if (mode.diffusivity_is_kinematic) {
    if (mode.include_eddy) {
      ComputeScalarDiffusionFluxes_N_Impl<true, true>(
        bx, domain, field, policy, reciprocalSpacing, u, v, mapfac_ux, mf_u_yface, mf_v_xface,
        mapfac_vy, edge_rec_ptr, edge_comp);
    } else {
      ComputeScalarDiffusionFluxes_N_Impl<true, false>(
        bx, domain, field, policy, reciprocalSpacing, u, v, mapfac_ux, mf_u_yface, mf_v_xface,
        mapfac_vy, edge_rec_ptr, edge_comp);
    }
  } else if (mode.include_eddy) {
    ComputeScalarDiffusionFluxes_N_Impl<false, true>(
      bx, domain, field, policy, reciprocalSpacing, u, v, mapfac_ux, mf_u_yface, mf_v_xface,
      mapfac_vy, edge_rec_ptr, edge_comp);
  } else {
    ComputeScalarDiffusionFluxes_N_Impl<false, false>(
      bx, domain, field, policy, reciprocalSpacing, u, v, mapfac_ux, mf_u_yface, mf_v_xface,
      mapfac_vy, edge_rec_ptr, edge_comp);
  }
}

template <bool ScaleMolByDensity, bool IncludeTurbulence>
inline void
ComputeScalarDiffusionFluxes_S_Impl (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const amrex::Real inv_cell_size,
  const amrex::Real inv_spacing_y,
  const amrex::Real* dz,
  const int klo,
  const int khi,
  const amrex::Array4<const amrex::Real>& u,
  const amrex::Array4<const amrex::Real>& v,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const amrex::Array4<const amrex::Real>& mf_u_yface,
  const amrex::Array4<const amrex::Real>& mf_v_xface,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const amrex::BCRec* edge_rec_ptr,
  const int edge_comp)
{
  using namespace amrex;
  const auto dom_lo = lbound(domain);
  const auto dom_hi = ubound(domain);
  const Box xbx = surroundingNodes(bx, 0);
  const Box ybx = surroundingNodes(bx, 1);
  const Box zbx = surroundingNodes(bx, 2);
  const auto coefficients = policy.coefficients;
  const auto prescribed = policy.prescribed;
  const auto diagnostic = policy.diagnostic;
  const auto surface = policy.surface;
  const int advected_comp = field.advected_comp;
  const int density_comp = field.density_comp;
  const int flux_evaluator = field.flux_evaluator;
  const auto scalar = field.scalar;
  const auto density = field.density;
  const auto visc_turb = field.visc_turb;
  const auto xflux = field.xflux;
  const auto yflux = field.yflux;
  const auto zflux = field.zflux;

  ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 1, 0, 0,
      coefficients.eddy_horiz_index);
    const bool on_surface =
      (surface.xlo && i == dom_lo.x) ||
      (surface.xhi && i == dom_hi.x + 1);
    bool domain_face_lo, domain_face_hi;
    ScalarDiffusionLateralDirFlags<0>(edge_rec_ptr[edge_comp], u, i, j, k, dom_lo, dom_hi,
                                    domain_face_lo, domain_face_hi);
    if (on_surface && prescribed.fixed_x_on_lateral) {
      xflux(i, j, k, flux_evaluator) = prescribed.x(i, j, k, prescribed.x_fixed_comp);
    } else {
      xflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_S_Horizontal<0>(
        scalar, advected_comp, i, j, k, coeff, inv_cell_size, mapfac_ux(i, j, 0),
        domain_face_lo, domain_face_hi);
    }
  });

  ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 0, 1, 0,
      coefficients.eddy_horiz_index);
    const bool on_surface =
      (surface.ylo && j == dom_lo.y) ||
      (surface.yhi && j == dom_hi.y + 1);
    bool domain_face_lo, domain_face_hi;
    ScalarDiffusionLateralDirFlags<1>(edge_rec_ptr[edge_comp], v, i, j, k, dom_lo, dom_hi,
                                    domain_face_lo, domain_face_hi);
    if (on_surface && prescribed.fixed_y_on_lateral) {
      yflux(i, j, k, flux_evaluator) = prescribed.y(i, j, k, prescribed.y_fixed_comp);
    } else {
      yflux(i, j, k, flux_evaluator) = ScalarDiffusionFaceFlux_S_Horizontal<1>(
        scalar, advected_comp, i, j, k, coeff, inv_spacing_y, mapfac_vy(i, j, 0),
        domain_face_lo, domain_face_hi);
    }
  });

  ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 0, 0, 1,
      coefficients.eddy_vertical_comp);
    const bool domain_face_lo =
      ((edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir) ||
       (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive)) &&
      k == dom_lo.z;
    const bool domain_face_hi =
      ((edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir) ||
       (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive)) &&
      k == dom_hi.z + 1;
    const bool on_surface =
      (surface.zlo && k == dom_lo.z) ||
      (surface.zhi && k == dom_hi.z + 1);
    const bool wraps_z = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::int_dir);
    const Real grad = StretchedScalarDerivative(
      scalar, advected_comp, i, j, k, dz, klo, khi, domain_face_lo, domain_face_hi, wraps_z);
    if (on_surface && prescribed.fixed_z_on_lateral) {
      zflux(i, j, k, flux_evaluator) = prescribed.z(i, j, k, prescribed.z_fixed_comp);
    } else if (on_surface) {
      zflux(i, j, k, flux_evaluator) = Real(0.0);
    } else {
      zflux(i, j, k, flux_evaluator) = -coeff * grad;
    }
    if (diagnostic.enabled && (diagnostic.record_on_surface || !on_surface)) {
      diagnostic.z(i, j, k, diagnostic.z_fixed_comp) = zflux(i, j, k, flux_evaluator);
    }
  });

  ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    xflux(i, j, k, flux_evaluator) /= mf_u_yface(i, j, 0);
  });
  ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    yflux(i, j, k, flux_evaluator) /= mf_v_xface(i, j, 0);
  });
}

inline void
ComputeScalarFaceFluxes_S (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const amrex::Real inv_cell_size,
  const amrex::Real inv_spacing_y,
  const amrex::Real* dz,
  const int klo,
  const int khi,
  const amrex::Array4<const amrex::Real>& u,
  const amrex::Array4<const amrex::Real>& v,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const amrex::Array4<const amrex::Real>& mf_u_yface,
  const amrex::Array4<const amrex::Real>& mf_v_xface,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const amrex::BCRec* edge_rec_ptr,
  const int edge_comp)
{
  const auto mode = policy.coefficient_switches;
  if (mode.diffusivity_is_kinematic) {
    if (mode.include_eddy) {
      ComputeScalarDiffusionFluxes_S_Impl<true, true>(
        bx, domain, field, policy, inv_cell_size, inv_spacing_y, dz, klo, khi, u, v,
        mapfac_ux, mf_u_yface, mf_v_xface, mapfac_vy, edge_rec_ptr, edge_comp);
    } else {
      ComputeScalarDiffusionFluxes_S_Impl<true, false>(
        bx, domain, field, policy, inv_cell_size, inv_spacing_y, dz, klo, khi, u, v,
        mapfac_ux, mf_u_yface, mf_v_xface, mapfac_vy, edge_rec_ptr, edge_comp);
    }
  } else if (mode.include_eddy) {
    ComputeScalarDiffusionFluxes_S_Impl<false, true>(
      bx, domain, field, policy, inv_cell_size, inv_spacing_y, dz, klo, khi, u, v,
      mapfac_ux, mf_u_yface, mf_v_xface, mapfac_vy, edge_rec_ptr, edge_comp);
  } else {
    ComputeScalarDiffusionFluxes_S_Impl<false, false>(
      bx, domain, field, policy, inv_cell_size, inv_spacing_y, dz, klo, khi, u, v,
      mapfac_ux, mf_u_yface, mf_v_xface, mapfac_vy, edge_rec_ptr, edge_comp);
  }
}

template <bool ScaleMolByDensity, bool IncludeTurbulence>
inline void
ComputeScalarDiffusionFluxes_T_Impl (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const ScalarDiffusionDiffusivities& vertical_diffusivities,
  const bool rotate,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& z_cc_field,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& u,
  const amrex::Array4<const amrex::Real>& v,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const amrex::BCRec* edge_rec_ptr,
  const int edge_comp)
{
  using namespace amrex;
  const auto dom_lo = lbound(domain);
  const auto dom_hi = ubound(domain);
  Box xbx = surroundingNodes(bx, 0);
  Box ybx = surroundingNodes(bx, 1);
  const Box zbx = surroundingNodes(bx, 2);
  if (xbx.smallEnd(2) != dom_lo.z) xbx.growLo(2, 1);
  if (ybx.smallEnd(2) != dom_lo.z) ybx.growLo(2, 1);
  if (xbx.bigEnd(2) != dom_hi.z) xbx.growHi(2, 1);
  if (ybx.bigEnd(2) != dom_hi.z) ybx.growHi(2, 1);

  const auto coefficients = policy.coefficients;
  const auto vertical = vertical_diffusivities;
  const auto prescribed = policy.prescribed;
  const auto diagnostic = policy.diagnostic;
  const auto surface = policy.surface;
  const int advected_comp = field.advected_comp;
  const int density_comp = field.density_comp;
  const int flux_evaluator = field.flux_evaluator;
  const auto scalar = field.scalar;
  const auto density = field.density;
  const auto visc_turb = field.visc_turb;
  const auto xflux = field.xflux;
  const auto yflux = field.yflux;
  const auto zflux = field.zflux;

  ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 1, 0, 0,
      coefficients.eddy_horiz_index);
    const bool on_lateral_face =
      (surface.xlo && i == dom_lo.x) ||
      (surface.xhi && i == dom_hi.x + 1);
    const bool on_zlo_surface =
      surface.zlo && rotate && k == dom_lo.z;

    if (on_lateral_face && prescribed.fixed_x_on_lateral) {
      xflux(i, j, k, flux_evaluator) = prescribed.x(i, j, k, prescribed.x_fixed_comp);
    } else if (on_zlo_surface && prescribed.fixed_x_on_zlo) {
      xflux(i, j, k, flux_evaluator) = prescribed.x(i, j, 0, prescribed.x_fixed_comp);
    } else {
      bool domain_face_lo, domain_face_hi;
      ScalarDiffusionLateralDirFlags<0>(edge_rec_ptr[edge_comp], u, i, j, k, dom_lo,
                                      dom_hi, domain_face_lo, domain_face_hi);
      xflux(i, j, k, flux_evaluator) = TerrainScalarDiffusionXFaceFlux(
        scalar, advected_comp, coeff, i, j, k, z_node_heights, z_cc_field, reciprocalSpacing, mapfac_ux,
        domain_face_lo, domain_face_hi);
    }
  });

  ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 0, 1, 0,
      coefficients.eddy_horiz_index);
    const bool on_lateral_face =
      (surface.ylo && j == dom_lo.y) ||
      (surface.yhi && j == dom_hi.y + 1);
    const bool on_zlo_surface =
      surface.zlo && rotate && k == dom_lo.z;

    if (on_lateral_face && prescribed.fixed_y_on_lateral) {
      yflux(i, j, k, flux_evaluator) = prescribed.y(i, j, k, prescribed.y_fixed_comp);
    } else if (on_zlo_surface && prescribed.fixed_y_on_zlo) {
      yflux(i, j, k, flux_evaluator) = prescribed.y(i, j, 0, prescribed.y_fixed_comp);
    } else {
      bool domain_face_lo, domain_face_hi;
      ScalarDiffusionLateralDirFlags<1>(edge_rec_ptr[edge_comp], v, i, j, k, dom_lo,
                                      dom_hi, domain_face_lo, domain_face_hi);
      yflux(i, j, k, flux_evaluator) = TerrainScalarDiffusionYFaceFlux(
        scalar, advected_comp, coeff, i, j, k, z_node_heights, z_cc_field, reciprocalSpacing, mapfac_vy,
        domain_face_lo, domain_face_hi);
    }
  });

  ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real coeff = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, vertical, i, j, k, 0, 0, 1,
      vertical.eddy_vertical_comp);
    const bool domain_face_lo =
      ((edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir) ||
       (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive)) &&
      k == dom_lo.z;
    const bool domain_face_hi =
      ((edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir) ||
       (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive)) &&
      k == dom_hi.z + 1;
    const bool on_surface =
      (surface.zlo && k == dom_lo.z) ||
      (surface.zhi && k == dom_hi.z + 1);

    const Real unscaled_flux = TerrainScalarDiffusionZFaceFlux(
      scalar, advected_comp, coeff, i, j, k, z_node_heights, reciprocalSpacing, domain_face_lo, domain_face_hi);

    if (on_surface && prescribed.fixed_z_on_lateral) {
      zflux(i, j, k, flux_evaluator) = prescribed.z(i, j, k, prescribed.z_fixed_comp);
    } else if (on_surface) {
      zflux(i, j, k, flux_evaluator) = Real(0.0);
    } else {
      zflux(i, j, k, flux_evaluator) = unscaled_flux;
    }
    if (diagnostic.enabled && (diagnostic.record_on_surface || !on_surface)) {
      diagnostic.z(i, j, k, diagnostic.z_fixed_comp) = zflux(i, j, k, flux_evaluator);
    }
  });
}

inline void
ComputeScalarFaceFluxes_T (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const ScalarDiffusionDiffusivities& vertical_diffusivities,
  const bool rotate,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& z_cc_field,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& u,
  const amrex::Array4<const amrex::Real>& v,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const amrex::BCRec* edge_rec_ptr,
  const int edge_comp)
{
  const auto mode = policy.coefficient_switches;
  const auto& vertical = vertical_diffusivities;
  if (mode.diffusivity_is_kinematic) {
    if (mode.include_eddy) {
      ComputeScalarDiffusionFluxes_T_Impl<true, true>(
        bx, domain, field, policy, vertical, rotate, z_node_heights, z_cc_field, reciprocalSpacing,
        u, v, mapfac_ux, mapfac_vy, edge_rec_ptr, edge_comp);
    } else {
      ComputeScalarDiffusionFluxes_T_Impl<true, false>(
        bx, domain, field, policy, vertical, rotate, z_node_heights, z_cc_field, reciprocalSpacing,
        u, v, mapfac_ux, mapfac_vy, edge_rec_ptr, edge_comp);
    }
  } else if (mode.include_eddy) {
    ComputeScalarDiffusionFluxes_T_Impl<false, true>(
      bx, domain, field, policy, vertical, rotate, z_node_heights, z_cc_field, reciprocalSpacing,
      u, v, mapfac_ux, mapfac_vy, edge_rec_ptr, edge_comp);
  } else {
    ComputeScalarDiffusionFluxes_T_Impl<false, false>(
      bx, domain, field, policy, vertical, rotate, z_node_heights, z_cc_field, reciprocalSpacing,
      u, v, mapfac_ux, mapfac_vy, edge_rec_ptr, edge_comp);
  }
}

inline void
ComputeScalarFaceFluxes_T (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const bool rotate,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& z_cc_field,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& u,
  const amrex::Array4<const amrex::Real>& v,
  const amrex::Array4<const amrex::Real>& mapfac_ux,
  const amrex::Array4<const amrex::Real>& mapfac_vy,
  const amrex::BCRec* edge_rec_ptr,
  const int edge_comp)
{
  ComputeScalarFaceFluxes_T(bx, domain, field, policy, policy.coefficients,
                               rotate, z_node_heights, z_cc_field, reciprocalSpacing, u, v, mapfac_ux, mapfac_vy,
                               edge_rec_ptr, edge_comp);
}

inline void
ComputeScalarDiffusionMappedTransfers_N (
  const amrex::Box& bx,
  const amrex::Array4<const amrex::Real>& unmapped_x_arr,
  const int unmapped_x_comp,
  const amrex::Array4<const amrex::Real>& unmapped_y_arr,
  const int unmapped_y_comp,
  const amrex::Array4<const amrex::Real>& unmapped_z_arr,
  const int unmapped_z_comp,
  const amrex::Array4<amrex::Real>& mapped_xflux_arr,
  const int mapped_xflux_comp,
  const amrex::Array4<amrex::Real>& mapped_yflux_arr,
  const int mapped_yflux_comp,
  const amrex::Array4<amrex::Real>& mapped_z,
  const int mapped_zflux_comp,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y)
{
  const amrex::Box xbx = amrex::surroundingNodes(bx, 0);
  const amrex::Box ybx = amrex::surroundingNodes(bx, 1);
  const amrex::Box zbx = amrex::surroundingNodes(bx, 2);
  amrex::ParallelFor(
    xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      mapped_xflux_arr(i, j, k, mapped_xflux_comp) =
        ScalarHorizontalFaceFlux(
          unmapped_x_arr(i, j, k, unmapped_x_comp), amrex::Real(1.0));
    });
  amrex::ParallelFor(
    ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      mapped_yflux_arr(i, j, k, mapped_yflux_comp) =
        ScalarHorizontalFaceFlux(
          unmapped_y_arr(i, j, k, unmapped_y_comp), amrex::Real(1.0));
    });
  amrex::ParallelFor(
    zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      mapped_z(i, j, k, mapped_zflux_comp) =
        ScalarDiffusionScaledVerticalFlux(
          unmapped_z_arr(i, j, k, unmapped_z_comp), mf_scale_x(i, j, 0), mf_scale_y(i, j, 0));
    });
}

inline void
ComputeScalarDiffusionMappedTransfers_S (
  const amrex::Box& bx,
  const amrex::Array4<const amrex::Real>& unmapped_x_arr,
  const int unmapped_x_comp,
  const amrex::Array4<const amrex::Real>& unmapped_y_arr,
  const int unmapped_y_comp,
  const amrex::Array4<const amrex::Real>& unmapped_z_arr,
  const int unmapped_z_comp,
  const amrex::Array4<amrex::Real>& mapped_xflux_arr,
  const int mapped_xflux_comp,
  const amrex::Array4<amrex::Real>& mapped_yflux_arr,
  const int mapped_yflux_comp,
  const amrex::Array4<amrex::Real>& mapped_z,
  const int mapped_zflux_comp,
  const amrex::Array4<const amrex::Real>& ax,
  const amrex::Array4<const amrex::Real>& ay,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y)
{
  const amrex::Box xbx = amrex::surroundingNodes(bx, 0);
  const amrex::Box ybx = amrex::surroundingNodes(bx, 1);
  const amrex::Box zbx = amrex::surroundingNodes(bx, 2);
  amrex::ParallelFor(
    xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      mapped_xflux_arr(i, j, k, mapped_xflux_comp) =
        ScalarHorizontalFaceFlux(
          unmapped_x_arr(i, j, k, unmapped_x_comp), ax(i, j, k));
    });
  amrex::ParallelFor(
    ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      mapped_yflux_arr(i, j, k, mapped_yflux_comp) =
        ScalarHorizontalFaceFlux(
          unmapped_y_arr(i, j, k, unmapped_y_comp), ay(i, j, k));
    });
  amrex::ParallelFor(
    zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      mapped_z(i, j, k, mapped_zflux_comp) =
        ScalarDiffusionScaledVerticalFlux(
          unmapped_z_arr(i, j, k, unmapped_z_comp), mf_scale_x(i, j, 0), mf_scale_y(i, j, 0));
    });
}

inline void
ComputeScalarDiffusionMappedTransfers_T (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const amrex::Array4<const amrex::Real>& unmapped_x_arr,
  const amrex::Array4<const amrex::Real>& unmapped_y_arr,
  const amrex::Array4<const amrex::Real>& unmapped_z_arr,
  const int unmapped_flux_comp,
  const amrex::Array4<amrex::Real>& mapped_xflux_arr,
  const int mapped_xflux_comp,
  const amrex::Array4<amrex::Real>& mapped_yflux_arr,
  const int mapped_yflux_comp,
  const amrex::Array4<amrex::Real>& mapped_z,
  const int mapped_zflux_comp,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& ax,
  const amrex::Array4<const amrex::Real>& ay,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_u_yface,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const amrex::Array4<const amrex::Real>& mf_v_xface,
  const bool omit_lower_surface_z_transfer,
  const bool omit_upper_z_transfer = false)
{
  const amrex::Box xbx = amrex::surroundingNodes(bx, 0);
  const amrex::Box ybx = amrex::surroundingNodes(bx, 1);
  const amrex::Box zbx = amrex::surroundingNodes(bx, 2);
  const amrex::Array4<const amrex::Real> xflux(unmapped_x_arr);
  const amrex::Array4<const amrex::Real> yflux(unmapped_y_arr);
  const amrex::Array4<const amrex::Real> zflux(unmapped_z_arr);
  amrex::ParallelFor(
    zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      const bool suppress =
        (omit_lower_surface_z_transfer && k == domain.smallEnd(2)) ||
        (omit_upper_z_transfer && k == domain.bigEnd(2) + 1);
      mapped_z(i, j, k, mapped_zflux_comp) =
        TerrainScalarDiffusionMappedZFlux(
          i, j, k, domain, xflux, yflux, zflux, unmapped_flux_comp, z_node_heights,
          reciprocalSpacing, mf_scale_x, mf_scale_y, suppress);
    });
  amrex::ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    mapped_xflux_arr(i, j, k, mapped_xflux_comp) = TerrainDiffusionMappedXFlux(
      unmapped_x_arr(i, j, k, unmapped_flux_comp), ax(i, j, k), mf_u_yface(i, j, 0));
  });
  amrex::ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    mapped_yflux_arr(i, j, k, mapped_yflux_comp) = TerrainDiffusionMappedYFlux(
      unmapped_y_arr(i, j, k, unmapped_flux_comp), ay(i, j, k), mf_v_xface(i, j, 0));
  });
}

inline void
SubtractScalarMappedDivergence (
  const amrex::Box& bx,
  const amrex::Array4<const amrex::Real>& mapped_xflux_arr,
  const int mapped_xflux_comp,
  const amrex::Array4<const amrex::Real>& mapped_yflux_arr,
  const int mapped_yflux_comp,
  const amrex::Array4<const amrex::Real>& mapped_z,
  const int mapped_zflux_comp,
  const amrex::Array4<amrex::Real>& rhs,
  const int rhs_comp,
  const amrex::Array4<const amrex::Real>& detJ,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y)
{
  const amrex::Real inv_cell_size = reciprocalSpacing[0];
  const amrex::Real inv_spacing_y = reciprocalSpacing[1];
  const amrex::Real inv_spacing_zeta = reciprocalSpacing[2];
  amrex::ParallelFor(
    bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      if (detJ(i, j, k) > amrex::Real(0.0)) {
        rhs(i, j, k, rhs_comp) -= ScalarDiffusionMappedDivergence(
          mapped_xflux_arr(i + 1, j, k, mapped_xflux_comp),
          mapped_xflux_arr(i, j, k, mapped_xflux_comp),
          mapped_yflux_arr(i, j + 1, k, mapped_yflux_comp),
          mapped_yflux_arr(i, j, k, mapped_yflux_comp),
          mapped_z(i, j, k + 1, mapped_zflux_comp),
          mapped_z(i, j, k, mapped_zflux_comp), inv_cell_size, inv_spacing_y, inv_spacing_zeta,
          mf_scale_x(i, j, 0), mf_scale_y(i, j, 0), detJ(i, j, k));
      }
    });
}

inline void
AccumulateScalarDiffusionMappedRhs_T (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& ax,
  const amrex::Array4<const amrex::Real>& ay,
  const amrex::Array4<const amrex::Real>& detJ,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_u_yface,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const amrex::Array4<const amrex::Real>& mf_v_xface,
  const bool skip_lower_z_flux,
  const bool skip_upper_z_flux)
{
  using namespace amrex;
  const auto dom_lo = lbound(domain);
  const auto dom_hi = ubound(domain);
  const Real inv_cell_size = reciprocalSpacing[0];
  const Real inv_spacing_y = reciprocalSpacing[1];
  const Real inv_stretched_dz = reciprocalSpacing[2];
  const Array4<const Real> xflux(field.xflux);
  const Array4<const Real> yflux(field.yflux);
  const Array4<const Real> zflux(field.zflux);
  const auto rhs = field.rhs;
  const int flux_evaluator = field.flux_evaluator;
  const int rhs_comp = field.rhs_comp;

  ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const Real mapped_xflux_lo = TerrainDiffusionMappedXFlux(
      xflux(i, j, k, flux_evaluator), ax(i, j, k), mf_u_yface(i, j, 0));
    const Real mapped_xflux_hi = TerrainDiffusionMappedXFlux(
      xflux(i + 1, j, k, flux_evaluator), ax(i + 1, j, k), mf_u_yface(i + 1, j, 0));
    const Real mapped_yflux_lo = TerrainDiffusionMappedYFlux(
      yflux(i, j, k, flux_evaluator), ay(i, j, k), mf_v_xface(i, j, 0));
    const Real mapped_yflux_hi = TerrainDiffusionMappedYFlux(
      yflux(i, j + 1, k, flux_evaluator), ay(i, j + 1, k), mf_v_xface(i, j + 1, 0));
    const Real vertical_transfer_lo = (skip_lower_z_flux && k == dom_lo.z)
                         ? Real(0.0)
                         : TerrainScalarDiffusionCorrectedZFlux(
                             i, j, k, domain, xflux, yflux, zflux, flux_evaluator,
                             z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y);
    const Real vertical_transfer_hi = (skip_upper_z_flux && k == dom_hi.z)
                         ? Real(0.0)
                         : TerrainScalarDiffusionCorrectedZFlux(
                             i, j, k + 1, domain, xflux, yflux, zflux, flux_evaluator,
                             z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y);
    const Real map_area_factor = mf_scale_x(i, j, 0) * mf_scale_y(i, j, 0);
    const Real divergence_total = TerrainDiffusionCellDivergence_T(
      mapped_xflux_hi, mapped_xflux_lo, mapped_yflux_hi, mapped_yflux_lo, vertical_transfer_hi, vertical_transfer_lo,
      inv_cell_size, inv_spacing_y, inv_stretched_dz, map_area_factor, detJ(i, j, k));
    rhs(i, j, k, rhs_comp) -= divergence_total;
  });
}

inline void
AccumulateScalarDiffusionRhs_N (
  const amrex::Box& bx,
  const amrex::Array4<const amrex::Real>& xflux,
  const amrex::Array4<const amrex::Real>& yflux,
  const amrex::Array4<const amrex::Real>& unmapped_zflux,
  const int flux_evaluator,
  const amrex::Array4<amrex::Real>& rhs,
  const int rhs_comp,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y)
{
  const amrex::Real inv_cell_size = reciprocalSpacing[0];
  const amrex::Real inv_spacing_y = reciprocalSpacing[1];
  const amrex::Real inv_stretched_dz = reciprocalSpacing[2];
  amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const amrex::Real map_area_factor = mf_scale_x(i, j, 0) * mf_scale_y(i, j, 0);
    rhs(i, j, k, rhs_comp) -=
      (xflux(i + 1, j, k, flux_evaluator) - xflux(i, j, k, flux_evaluator)) * inv_cell_size *
        map_area_factor +
      (yflux(i, j + 1, k, flux_evaluator) - yflux(i, j, k, flux_evaluator)) * inv_spacing_y *
        map_area_factor +
      (unmapped_zflux(i, j, k + 1, flux_evaluator) - unmapped_zflux(i, j, k, flux_evaluator)) * inv_stretched_dz;
  });
}

inline void
AccumulateScalarDiffusionRhs_S (
  const amrex::Box& bx,
  const amrex::Array4<const amrex::Real>& xflux,
  const amrex::Array4<const amrex::Real>& yflux,
  const amrex::Array4<const amrex::Real>& unmapped_zflux,
  const int flux_evaluator,
  const amrex::Array4<amrex::Real>& rhs,
  const int rhs_comp,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const amrex::Real inv_cell_size,
  const amrex::Real inv_spacing_y,
  const amrex::Real* dz)
{
  amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    const amrex::Real map_area_factor = mf_scale_x(i, j, 0) * mf_scale_y(i, j, 0);
    const amrex::Real inv_layer_dz = amrex::Real(1.0) / dz[k];
    const amrex::Real divergence_total =
      (xflux(i + 1, j, k, flux_evaluator) - xflux(i, j, k, flux_evaluator)) * inv_cell_size *
        map_area_factor +
      (yflux(i, j + 1, k, flux_evaluator) - yflux(i, j, k, flux_evaluator)) * inv_spacing_y *
        map_area_factor +
      (unmapped_zflux(i, j, k + 1, flux_evaluator) - unmapped_zflux(i, j, k, flux_evaluator)) * inv_layer_dz;
    rhs(i, j, k, rhs_comp) -= divergence_total;
  });
}

template <bool ScaleMolByDensity, bool IncludeTurbulence>
inline void
RemoveTerrainMetricImplicitPart_T_Impl (
  const amrex::Box& zbx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionDiffusivities& coefficients,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const amrex::Real implicit_fraction)
{
  using namespace amrex;
  const int domain_vert_lo = domain.smallEnd(2);
  const int domain_k_hi = domain.bigEnd(2);
  const auto scalar = field.scalar;
  const auto density = field.density;
  const auto visc_turb = field.visc_turb;
  const auto zflux = field.zflux;
  const int advected_comp = field.advected_comp;
  const int density_comp = field.density_comp;
  const int flux_evaluator = field.flux_evaluator;
  ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    if (!TerrainMetricInteriorFace(k, domain_vert_lo, domain_k_hi)) { return; }
    const Real kh = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 0, 0, 1,
      coefficients.eddy_horiz_index);
    const Real h_zeta = Compute_scale_zeta_AtKface(i, j, k, reciprocalSpacing, z_node_heights);
    const Real grad_z = (reciprocalSpacing[2] / h_zeta) *
      (scalar(i, j, k, advected_comp) - scalar(i, j, k - 1, advected_comp));
    const Real metric = TerrainMetricCellFactor(
      Compute_scale_xi_AtKface(i, j, k, reciprocalSpacing, z_node_heights),
      Compute_scale_eta_AtKface(i, j, k, reciprocalSpacing, z_node_heights),
      mf_scale_x(i, j, 0), mf_scale_y(i, j, 0));
    zflux(i, j, k, flux_evaluator) += implicit_fraction * kh * metric * grad_z;
  });
}

inline void
RemoveImplicitTerrainMetric_T (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const amrex::Real implicit_fraction)
{
  const amrex::Box zbx = amrex::surroundingNodes(bx, 2);
  const auto mode = policy.coefficient_switches;
  if (mode.diffusivity_is_kinematic) {
    if (mode.include_eddy) {
      RemoveTerrainMetricImplicitPart_T_Impl<true, true>(
        zbx, domain, field, policy.coefficients, z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y, implicit_fraction);
    } else {
      RemoveTerrainMetricImplicitPart_T_Impl<true, false>(
        zbx, domain, field, policy.coefficients, z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y, implicit_fraction);
    }
  } else if (mode.include_eddy) {
    RemoveTerrainMetricImplicitPart_T_Impl<false, true>(
      zbx, domain, field, policy.coefficients, z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y, implicit_fraction);
  } else {
    RemoveTerrainMetricImplicitPart_T_Impl<false, false>(
      zbx, domain, field, policy.coefficients, z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y, implicit_fraction);
  }
}

inline void
RescaleScalarVerticalFlux (
  const amrex::Box& zbx,
  const amrex::Array4<amrex::Real>& unmapped_zflux,
  const int flux_evaluator,
  const amrex::Real explicit_weight)
{
  amrex::ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    unmapped_zflux(i, j, k, flux_evaluator) *= explicit_weight;
  });
}

template <bool ScaleMolByDensity, bool IncludeTurbulence>
inline void
AddScalarNonlocalVerticalFlux_Impl (
  const amrex::Box& zbx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionDiffusivities& coefficients,
  const int nonlocal_comp,
  const amrex::Array4<const amrex::Real>& blocked_face_mask)
{
  using namespace amrex;
  const int domain_vert_lo = domain.smallEnd(2);
  const int domain_k_hi = domain.bigEnd(2);
  const auto density = field.density;
  const auto visc_turb = field.visc_turb;
  const auto zflux = field.zflux;
  const int density_comp = field.density_comp;
  const int flux_evaluator = field.flux_evaluator;
  ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    if (k <= domain_vert_lo || k > domain_k_hi) { return; }
    if (blocked_face_mask && blocked_face_mask.contains(i, j, k) && blocked_face_mask(i, j, k) == Real(0.0)) {
      return;
    }
    const Real rho_visc = ScalarFaceCoefficient<
      ScaleMolByDensity, IncludeTurbulence>(
      density, density_comp, visc_turb, coefficients, i, j, k, 0, 0, 1,
      coefficients.eddy_vertical_comp);
    const Real face_eddy_coeff = Real(0.5) *
      (visc_turb(i, j, k, nonlocal_comp) + visc_turb(i, j, k - 1, nonlocal_comp));
    zflux(i, j, k, flux_evaluator) += rho_visc * face_eddy_coeff;
  });
}

inline void
AddScalarNonlocalVerticalFlux (
  const amrex::Box& zbx,
  const amrex::Box& domain,
  const ScalarDiffusionStateViews& field,
  const ScalarDiffusionFluxOptions& policy,
  const int nonlocal_comp,
  const amrex::Array4<const amrex::Real>& blocked_face_mask = {})
{
  if (!field.visc_turb) { return; }
  const auto mode = policy.coefficient_switches;
  if (mode.diffusivity_is_kinematic) {
    if (mode.include_eddy) {
      AddScalarNonlocalVerticalFlux_Impl<true, true>(
        zbx, domain, field, policy.coefficients, nonlocal_comp, blocked_face_mask);
    } else {
      AddScalarNonlocalVerticalFlux_Impl<true, false>(
        zbx, domain, field, policy.coefficients, nonlocal_comp, blocked_face_mask);
    }
  } else if (mode.include_eddy) {
    AddScalarNonlocalVerticalFlux_Impl<false, true>(
      zbx, domain, field, policy.coefficients, nonlocal_comp, blocked_face_mask);
  } else {
    AddScalarNonlocalVerticalFlux_Impl<false, false>(
      zbx, domain, field, policy.coefficients, nonlocal_comp, blocked_face_mask);
  }
}


using ScalarDiffusionRefluxArrays = amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>;

inline void
AddScalarDiffusionCoarseFineFluxes_N (
  const amrex::Box& bx,
  const amrex::Array4<const amrex::Real>& xflux,
  const amrex::Array4<const amrex::Real>& yflux,
  const amrex::Array4<const amrex::Real>& zflux,
  const int flux_evaluator,
  const ScalarDiffusionRefluxArrays& reflux,
  const int state_comp,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y)
{
  amrex::ParallelFor(amrex::surroundingNodes(bx, 0), amrex::surroundingNodes(bx, 1),
                     amrex::surroundingNodes(bx, 2),
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[0](i, j, k, state_comp) += xflux(i, j, k, flux_evaluator);
    },
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[1](i, j, k, state_comp) += yflux(i, j, k, flux_evaluator);
    },
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[2](i, j, k, state_comp) += zflux(i, j, k, flux_evaluator) / (mf_scale_x(i, j, 0) * mf_scale_y(i, j, 0));
    });
}

inline void
AddScalarDiffusionCoarseFineFluxes_S (
  const amrex::Box& bx,
  const amrex::Array4<const amrex::Real>& xflux,
  const amrex::Array4<const amrex::Real>& yflux,
  const amrex::Array4<const amrex::Real>& zflux,
  const int flux_evaluator,
  const ScalarDiffusionRefluxArrays& reflux,
  const int state_comp,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const amrex::Real* dz,
  const amrex::Real inv_stretched_dz)
{
  amrex::ParallelFor(amrex::surroundingNodes(bx, 0), amrex::surroundingNodes(bx, 1),
                     amrex::surroundingNodes(bx, 2),
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[0](i, j, k, state_comp) += dz[k] * inv_stretched_dz * xflux(i, j, k, flux_evaluator);
    },
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[1](i, j, k, state_comp) += dz[k] * inv_stretched_dz * yflux(i, j, k, flux_evaluator);
    },
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[2](i, j, k, state_comp) += zflux(i, j, k, flux_evaluator) / (mf_scale_x(i, j, 0) * mf_scale_y(i, j, 0));
    });
}

inline void
AddScalarDiffusionCoarseFineFluxes_T (
  const amrex::Box& bx,
  const amrex::Box& domain,
  const amrex::Array4<const amrex::Real>& xflux,
  const amrex::Array4<const amrex::Real>& yflux,
  const amrex::Array4<const amrex::Real>& zflux,
  const int flux_evaluator,
  const ScalarDiffusionRefluxArrays& reflux,
  const int state_comp,
  const amrex::Array4<const amrex::Real>& z_node_heights,
  const amrex::Array4<const amrex::Real>& ax,
  const amrex::Array4<const amrex::Real>& ay,
  const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
  const amrex::Array4<const amrex::Real>& mf_scale_x,
  const amrex::Array4<const amrex::Real>& mf_scale_y,
  const amrex::Array4<const amrex::Real>& mf_u_yface,
  const amrex::Array4<const amrex::Real>& mf_v_xface,
  const bool skip_lower_z_flux,
  const bool skip_upper_z_flux)
{
  const int domain_vert_lo = domain.smallEnd(2);
  const int domain_k_hi = domain.bigEnd(2);
  amrex::ParallelFor(amrex::surroundingNodes(bx, 0), amrex::surroundingNodes(bx, 1),
                     amrex::surroundingNodes(bx, 2),
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[0](i, j, k, state_comp) +=
        TerrainDiffusionMappedXFlux(xflux(i, j, k, flux_evaluator), ax(i, j, k), mf_u_yface(i, j, 0));
    },
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      reflux[1](i, j, k, state_comp) +=
        TerrainDiffusionMappedYFlux(yflux(i, j, k, flux_evaluator), ay(i, j, k), mf_v_xface(i, j, 0));
    },
    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      const amrex::Real Gz = ((skip_lower_z_flux && k == domain_vert_lo) ||
                              (skip_upper_z_flux && k == domain_k_hi + 1))
                           ? amrex::Real(0.0)
                           : TerrainScalarDiffusionCorrectedZFlux(i, j, k, domain, xflux, yflux, zflux,
                                                             flux_evaluator, z_node_heights, reciprocalSpacing,
                                                             mf_scale_x, mf_scale_y);
      reflux[2](i, j, k, state_comp) += Gz / (mf_scale_x(i, j, 0) * mf_scale_y(i, j, 0));
    });
}

#endif
