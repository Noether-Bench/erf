#include "AtmSim_Diffusion.H"
#include "AtmSim_EddyViscosity.H"
#include "ATMSIM_ColumnTriSolve.H"
#include "ATMSIM_GetDensityDiffusivity.H"
#include "AtmSim_GetRhoAlphaForFaces.H"
#include "ATMSIM_WallStencilWeights.H"
#include "AtmSim_NativeScalarDiffusion.H"
#include "ATMSIM_TerrainStressCoeffs.H"

using namespace amrex;

void
SolveImplicitScalarDiffusion_N (const Box& bx,
                          const Box& domain,
                          const int level,
                          const int n,
                          const double implicit_timestep,
                          const GpuArray<Real, AMREX_SPACEDIM*2>& bc_gradient_vals,
                          const Array4<      Real>& cell_values,
                          const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                          const Array4<const Real>& scalar_vert_flux,
                          const Array4<const Real>& visc_turb,
                          const SolverSettings& solveConfig,
                          const BCRec* edge_rec_ptr,
                          const bool use_SurfaceModel,
                          const Real implicit_fraction,
                          const Array4<const Real>& blocked_face_mask,
                          const Array4<const Real>& wall_pinned_value)
{
    const bool wall_face_present = static_cast<bool>(blocked_face_mask);
    const bool wall_pin_present = static_cast<bool>(wall_pinned_value);

    BL_PROFILE_VAR("VertStateDiffProfile_N()",VertStateDiffProfile_N);

    Real dt = static_cast<Real>(implicit_timestep);

#include "ATMSIM_SetupVertDiff.H"
    const int quantity_index  = n;
    const int prim_var_index = quantity_index - 1;
    const int prim_scalar_index = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ? PrimTracer_comp : prim_var_index;

    int ilo = bx.smallEnd(0);
    int ihi = bx.bigEnd(0);
    int jlo = bx.smallEnd(1);
    int jhi = bx.bigEnd(1);
    int klo = bx.smallEnd(2);
    int khi = bx.bigEnd(2);
    amrex::ignore_unused(ilo, ihi, jlo, jhi);


    amrex::FArrayBox source_vec_fab, solution_fab, gain_coeff_fab;
           source_vec_fab.resize(bx,1, amrex::The_Async_Arena());
          solution_fab.resize(bx,1, amrex::The_Async_Arena());
        gain_coeff_fab.resize(bx,1, amrex::The_Async_Arena());
    auto const& source_vec_arr        =        source_vec_fab.array();
    auto const& solution_arr       =       solution_fab.array();
    auto const& upper_diag_arr     =     gain_coeff_fab.array();

    Real inv_stretched_dz = reciprocalSpacing[2];

    const int edge_comp = ResolveQuantityDiffusionPolicy(quantity_index, solveConfig.diffusionSettings).edge_comp;
    bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
    bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
    bool neumann_bottom  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::neumann);
    bool neumann_top  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::neumann);
    amrex::ignore_unused(first_order_extrap_bottom, first_order_extrap_top);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(first_order_extrap_bottom || neumann_bottom || use_SurfaceModel,
                                     "Unexpected lower BC for scalars used with implicit vertical diffusion");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(first_order_extrap_top || neumann_top,
                                     "Unexpected upper BC for scalars used with implicit vertical diffusion");

    const bool pinned_bottom_tke = (quantity_index == RhoTurbEnergy_comp) && (klo == domain.smallEnd(2)) &&
                         (solveConfig.turbSettings[level].rans_model == ClosureType::tkeTransport) &&
                         solveConfig.turbSettings[level].k_fixed_value_bc;

    const bool at_bottom_boundary = (klo == domain.smallEnd(2));
    const bool at_top_boundary = (khi == domain.bigEnd(2));

    Real implicit_step_scale = implicit_fraction * dt * inv_stretched_dz;

#ifdef AMREX_USE_GPU
    ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
#else
    for (int j(jlo); j<=jhi; ++j) {
        for (int i(ilo); i<=ihi; ++i) {
#endif
            Real rhoDiffusivity_lo, densityDiffusivity_hi;
            Real sub_diag, slope_frac, super_diag, inv_pivot;
            {
                getDensityDiffusivity(i, j, klo, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                            d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);

                sub_diag      = zero;
                if (!at_bottom_boundary) { sub_diag = -implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz; }
                super_diag      = (pinned_bottom_tke) ? zero : -implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz;
                if (wall_face_present) {
                    sub_diag *= blocked_face_mask(i,j,klo);
                    super_diag *= blocked_face_mask(i,j,klo+1);
                }
                const bool pinned_bottom_here = wall_pin_present && (wall_pinned_value(i,j,klo) >= zero);
                if (pinned_bottom_here) { sub_diag = zero; super_diag = zero; }
                slope_frac      = cell_values(i,j,klo,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one;

                source_vec_arr(i,j,klo) = cell_values(i,j,klo,n);
                if (pinned_bottom_here) {
                } else if (!at_bottom_boundary) {
                    source_vec_arr(i,j,klo) -= sub_diag * (cell_values(i,j,klo-1,n) / cell_values(i,j,klo-1,ConsDensity_comp));
                } else if (pinned_bottom_tke) {
                } else if (use_SurfaceModel && scalar_vert_flux && !(wall_face_present && blocked_face_mask(i,j,klo) == zero)) {
                    source_vec_arr(i,j,klo) +=  implicit_step_scale * scalar_vert_flux(i,j,klo);
                } else if (neumann_bottom) {
                    source_vec_arr(i,j,klo) += -implicit_step_scale * rhoDiffusivity_lo * bc_gradient_vals[2];
                }

                source_vec_arr(i,j,klo)    /= slope_frac;
                upper_diag_arr(i,j,klo)  = super_diag / slope_frac;
            }

            for (int k(klo+1); k < khi; k++) {
                getDensityDiffusivity(i, j, k, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                            d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);

                sub_diag      = -implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz;
                super_diag      = -implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz;
                if (wall_face_present) {
                    sub_diag *= blocked_face_mask(i,j,k);
                    super_diag *= blocked_face_mask(i,j,k+1);
                }
                const bool pin_here = wall_pin_present && (wall_pinned_value(i,j,k) >= zero);
                if (pin_here) { sub_diag = zero; super_diag = zero; }
                slope_frac      = cell_values(i,j,k,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,k-1));

                source_vec_arr(i,j,k)    = cell_values(i,j,k,n);

                source_vec_arr(i,j,k)    = (source_vec_arr(i,j,k) - sub_diag * source_vec_arr(i,j,k-1)) * inv_pivot;
                upper_diag_arr(i,j,k) = super_diag * inv_pivot;
            }

            {
                getDensityDiffusivity(i, j, khi, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                            d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);

                sub_diag      = -implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz;
                super_diag      = zero;
                if (!at_top_boundary) { super_diag = -implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz; }
                if (wall_face_present) {
                    sub_diag *= blocked_face_mask(i,j,khi);
                    if (!at_top_boundary) { super_diag *= blocked_face_mask(i,j,khi+1); }
                }
                slope_frac      = cell_values(i,j,khi,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,khi-1));

                source_vec_arr(i,j,khi) = cell_values(i,j,khi,n);
                if (!at_top_boundary) {
                    source_vec_arr(i,j,khi) -= super_diag * (cell_values(i,j,khi+1,n) / cell_values(i,j,khi+1,ConsDensity_comp));
                } else if (neumann_top) {
                    source_vec_arr(i,j,khi) -= -implicit_step_scale * densityDiffusivity_hi * bc_gradient_vals[5];
                }

                solution_arr(i,j,khi) = (source_vec_arr(i,j,khi) - sub_diag * source_vec_arr(i,j,khi-1)) * inv_pivot;
            }

            for (int k(khi-1); k>=klo; --k) {
                solution_arr(i,j,k) = source_vec_arr(i,j,k) - upper_diag_arr(i,j,k) * solution_arr(i,j,k+1);
            }

            for (int k(klo); k<=khi; ++k) {
                cell_values(i,j,k,n) = cell_values(i,j,k,ConsDensity_comp) * solution_arr(i,j,k);
            }

#ifdef AMREX_USE_GPU
    });
#else
      }
    }
#endif
}

template <int stagger_axis>
void
SolveImplicitMomentumDiffusion_N (const Box& bx,
                        const Box& domain,
                        const int level,
                        const double implicit_timestep,
                        const Array4<const int >& column_extent_arr,
                        const Array4<const Real>& cell_values,
                        const Array4<      Real>& face_result_arr,
                        const Array4<const Real>& tau,
                        const Array4<const Real>& stress_adjust_arr,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const Array4<const Real>& visc_turb,
                        const SolverSettings &solveConfig,
                        const BCRec* edge_rec_ptr,
                        const bool use_SurfaceModel,
                        const Real implicit_fraction,
                        const Array4<const Real>& blocked_face_mask)
{
    const bool wall_face_present = static_cast<bool>(blocked_face_mask);

    BL_PROFILE_VAR("VertMomDiffProfile_N()",VertMomDiffProfile_N);

    Real dt = static_cast<Real>(implicit_timestep);

    DiffusionSettings dc = solveConfig.diffusionSettings;
    TurbulenceConfig tc = solveConfig.turbSettings[level];
    bool const_diff_mode  = (dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity);
    bool turbulence_on   = tc.use_eddy_diffusivity;
    Real visc_eff = (const_diff_mode) ? dc.shear_viscosity / dc.transport_ref_density
                            : dc.shear_viscosity;

    constexpr int ioff = (stagger_axis == 0) ? 1 : 0;
    constexpr int joff = (stagger_axis == 1) ? 1 : 0;

    int ilo = bx.smallEnd(0);
    int ihi = bx.bigEnd(0);
    int jlo = bx.smallEnd(1);
    int jhi = bx.bigEnd(1);
    int box_bottom_index = bx.smallEnd(2);
    int box_top_index = bx.bigEnd(2);
    amrex::ignore_unused(ilo, ihi, jlo, jhi);

    const int domain_vert_lo = domain.smallEnd(2);
    const int domain_k_hi = domain.bigEnd(2);

    amrex::FArrayBox source_vec_fab, solution_fab, gain_coeff_fab;
           source_vec_fab.resize(bx,1, amrex::The_Async_Arena());
          solution_fab.resize(bx,1, amrex::The_Async_Arena());
        gain_coeff_fab.resize(bx,1, amrex::The_Async_Arena());
    auto const& source_vec_arr        =        source_vec_fab.array();
    auto const& solution_arr       =       solution_fab.array();
    auto const& upper_diag_arr     =     gain_coeff_fab.array();

    Real inv_stretched_dz = reciprocalSpacing[2];

    int edge_comp = BoundaryFieldIds::x_vel_bc + stagger_axis;
    bool dirichlet_on_zlo  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir ||
                            edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive);
    bool dirichlet_on_zhi  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir ||
                            edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive);
    bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
    bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
    amrex::ignore_unused(first_order_extrap_bottom,first_order_extrap_top);

    AMREX_ASSERT_WITH_MESSAGE(first_order_extrap_bottom || dirichlet_on_zlo || use_SurfaceModel,
                              "Unexpected lower BC for momentum used with implicit vertical diffusion");
    AMREX_ASSERT_WITH_MESSAGE(first_order_extrap_top || dirichlet_on_zhi,
                              "Unexpected upper BC for momentum used with implicit vertical diffusion");

    Real implicit_step_scale = implicit_fraction * dt * inv_stretched_dz;

#ifdef AMREX_USE_GPU
    ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
#else
    for (int j(jlo); j<=jhi; ++j) {
      for (int i(ilo); i<=ihi; ++i) {
#endif

          const int klo = amrex::max(box_bottom_index, column_extent_arr(i-ioff,j-joff,0,0),
                                              column_extent_arr(i     ,j     ,0,0));
          const int khi = amrex::min(box_top_index, column_extent_arr(i-ioff,j-joff,0,1),
                                              column_extent_arr(i     ,j     ,0,1));

#ifdef AMREX_USE_GPU
          if (khi <= klo) { return; }
#else
          if (khi <= klo) { continue; }
#endif

          Real rho_face_impl, rhoDiffusivity_lo, densityDiffusivity_hi;
          Real sub_diag, slope_frac, super_diag, inv_pivot;
          {
              rho_face_impl = half_value * (cell_values(i,j,klo,ConsDensity_comp) + cell_values(i-ioff,j-joff,klo,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, klo, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);

              sub_diag = zero;
              super_diag = -implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz;
              if (wall_face_present) { super_diag *= blocked_face_mask(i,j,klo+1); }

              source_vec_arr(i,j,klo) = face_result_arr(i,j,klo);

              if (klo != domain_vert_lo) {
                  sub_diag = -implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz;
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo));
                  const Real density_below_face = half_value * ( cell_values(i     ,j     ,klo-1,ConsDensity_comp)
                                                  + cell_values(i-ioff,j-joff,klo-1,ConsDensity_comp) );
                  source_vec_arr(i,j,klo) -= sub_diag * (face_result_arr(i,j,klo-1) / density_below_face);
              } else if (dirichlet_on_zlo) {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo));
                  const WallStencilWeights wc = WallDerivCoeffsUniform();
                  sub_diag  = implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz * wc.wall_weight;
                  super_diag += implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz * wc.c_1;
                  const Real density_at_wall = half_value * ( cell_values(i     ,j     ,klo-1,ConsDensity_comp)
                                                 + cell_values(i-ioff,j-joff,klo-1,ConsDensity_comp) );
                  const Real wall_motion = face_result_arr(i,j,klo-1) / density_at_wall;
                  source_vec_arr(i,j,klo) -= sub_diag * wall_motion;
              } else if (use_SurfaceModel) {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - tau(i,j,klo));
                  source_vec_arr(i,j,klo) += implicit_step_scale * tau(i,j,klo);
              } else {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo));
              }

              if (wall_face_present) { sub_diag *= blocked_face_mask(i,j,klo); }
              slope_frac      = rho_face_impl - sub_diag - super_diag;
              inv_pivot = one;

              source_vec_arr(i,j,klo)    /= slope_frac;
              upper_diag_arr(i,j,klo)  = super_diag / slope_frac;
          }

          for (int k(klo+1); k < khi; k++) {
              rho_face_impl = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i-ioff,j-joff,k,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, k, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);

              sub_diag      = -implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz;
              super_diag      = -implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz;
              if (wall_face_present) {
                  sub_diag *= blocked_face_mask(i,j,k);
                  super_diag *= blocked_face_mask(i,j,k+1);
              }
              slope_frac      = rho_face_impl - sub_diag - super_diag;
              inv_pivot = one/ (slope_frac - sub_diag * upper_diag_arr(i,j,k-1));

              source_vec_arr(i,j,k)    = face_result_arr(i,j,k);
              source_vec_arr(i,j,k)   += implicit_step_scale * (stress_adjust_arr(i,j,k+1) - stress_adjust_arr(i,j,k));

              source_vec_arr(i,j,k)    = (source_vec_arr(i,j,k) - sub_diag * source_vec_arr(i,j,k-1)) * inv_pivot;
              upper_diag_arr(i,j,k) = super_diag * inv_pivot;
          }

          {
              rho_face_impl = half_value * (cell_values(i,j,khi,ConsDensity_comp) + cell_values(i-ioff,j-joff,khi,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, khi, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);

              sub_diag = -implicit_step_scale * rhoDiffusivity_lo * inv_stretched_dz;
              super_diag = zero;
              if (wall_face_present) { sub_diag *= blocked_face_mask(i,j,khi); }

              source_vec_arr(i,j,khi)  = face_result_arr(i,j,khi);
              source_vec_arr(i,j,khi) += implicit_step_scale * (stress_adjust_arr(i,j,khi+1) - stress_adjust_arr(i,j,khi));

              if (khi != domain_k_hi) {
                  super_diag = -implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz;
                  const Real density_above_face = half_value * ( cell_values(i     ,j     ,khi+1,ConsDensity_comp)
                                                  + cell_values(i-ioff,j-joff,khi+1,ConsDensity_comp) );
                  source_vec_arr(i,j,khi) -= super_diag * (face_result_arr(i,j,khi+1) / density_above_face);
              } else if (dirichlet_on_zhi) {
                  const WallStencilWeights wc = WallDerivCoeffsUniform();
                  super_diag  = implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz * wc.wall_weight;
                  sub_diag += implicit_step_scale * densityDiffusivity_hi * inv_stretched_dz * wc.c_1;
                  const Real density_at_wall = half_value * ( cell_values(i     ,j     ,khi+1,ConsDensity_comp)
                                                 + cell_values(i-ioff,j-joff,khi+1,ConsDensity_comp) );
                  const Real wall_motion = face_result_arr(i,j,khi+1) / density_at_wall;
                  source_vec_arr(i,j,khi) -= super_diag * wall_motion;
              }

              slope_frac      = rho_face_impl - sub_diag - super_diag;
              inv_pivot = one/ (slope_frac - sub_diag * upper_diag_arr(i,j,khi-1));

              solution_arr(i,j,khi) = (source_vec_arr(i,j,khi) - sub_diag * source_vec_arr(i,j,khi-1)) * inv_pivot;
          }

          for (int k(khi-1); k>=klo; --k) {
              solution_arr(i,j,k) = source_vec_arr(i,j,k) - upper_diag_arr(i,j,k) * solution_arr(i,j,k+1);
          }

          for (int k(klo); k<=khi; ++k) {
              rho_face_impl = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i-ioff,j-joff,k,ConsDensity_comp));
              face_result_arr(i,j,k) = rho_face_impl * solution_arr(i,j,k);
          }

#ifdef AMREX_USE_GPU
    });
#else
      }
    }
#endif
}

#define INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(FACE_AXIS) \
    template void SolveImplicitMomentumDiffusion_N<FACE_AXIS> ( \
        const Box&, \
        const Box&, \
        const int, \
        const double, \
        const Array4<const int >&, \
        const Array4<const Real>&, \
        const Array4<      Real>&, \
        const Array4<const Real>&, \
        const Array4<const Real>&, \
        const GpuArray<Real, AMREX_SPACEDIM>&, \
        const Array4<const Real>&, \
        const SolverSettings&, \
        const BCRec*, \
        const bool, \
        const Real, \
        const Array4<const Real>&);
INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(0)
INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(1)
#undef INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG

void
ComputeImplicitRefluxFlux_N (const Box& bx,
                                 const Box& domain,
                                 const int level,
                                 const int n,
                                 const Real implicit_fraction,
                                 const Array4<const Real>& cell_values,
                                 const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                 const Array4<const Real>& visc_turb,
                                 const SolverSettings& solveConfig,
                                 const Array4<const Real>& mf_scale_x,
                                 const Array4<const Real>& mf_scale_y,
                                 const Array4<      Real>& zflux)
{
#include "ATMSIM_SetupVertDiff.H"
    const int quantity_index  = n;
    const int prim_var_index = quantity_index - 1;
    const int prim_scalar_index = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ? PrimTracer_comp : prim_var_index;
    const int khi = bx.bigEnd(2);
    const Real inv_stretched_dz = reciprocalSpacing[2];

    ParallelFor(surroundingNodes(bx,2), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (k == dom_lo.z || k == dom_hi.z+1) { zflux(i,j,k) = zero; return; }
        Real rhoDiffusivity_lo, densityDiffusivity_hi;
        const int kc = (k <= khi) ? k : k-1;
        getDensityDiffusivity(i, j, kc, rhoDiffusivity_lo, densityDiffusivity_hi, cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                    d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);
        const Real rho_visc = (k <= khi) ? rhoDiffusivity_lo : densityDiffusivity_hi;
        const Real phi_hi = cell_values(i,j,k  ,n) / cell_values(i,j,k  ,ConsDensity_comp);
        const Real phi_lo = cell_values(i,j,k-1,n) / cell_values(i,j,k-1,ConsDensity_comp);
        const Real G = -implicit_fraction * rho_visc * inv_stretched_dz * (phi_hi - phi_lo);
        zflux(i,j,k) = G / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
    });
}

void
SolveImplicitScalarDiffusion_S (const Box& bx,
                          const Box& domain,
                          const int level,
                          const int n,
                          const double implicit_timestep,
                          const GpuArray<Real, AMREX_SPACEDIM*2>& bc_gradient_vals,
                          const Array4<      Real>& cell_values,
                          const Gpu::DeviceVector<Real>& stretch_dz_dev,
                          const Array4<const Real>& scalar_vert_flux,
                          const Array4<const Real>& visc_turb,
                          const SolverSettings& solveConfig,
                          const BCRec* edge_rec_ptr,
                          const bool use_SurfaceModel,
                          const Real implicit_fraction)
{
    BL_PROFILE_VAR("VertStateDiffProfile_S()",VertStateDiffProfile_S);

    Real dt = static_cast<Real>(implicit_timestep);

#include "ATMSIM_SetupVertDiff.H"
    const int quantity_index  = n;
    const int prim_var_index = quantity_index - 1;
    const int prim_scalar_index = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ? PrimTracer_comp : prim_var_index;

    int ilo = bx.smallEnd(0);
    int ihi = bx.bigEnd(0);
    int jlo = bx.smallEnd(1);
    int jhi = bx.bigEnd(1);
    int klo = bx.smallEnd(2);
    int khi = bx.bigEnd(2);
    amrex::ignore_unused(ilo, ihi, jlo, jhi);


    amrex::FArrayBox source_vec_fab, solution_fab, gain_coeff_fab;
           source_vec_fab.resize(bx,1, amrex::The_Async_Arena());
          solution_fab.resize(bx,1, amrex::The_Async_Arena());
        gain_coeff_fab.resize(bx,1, amrex::The_Async_Arena());
    auto const& source_vec_arr        =        source_vec_fab.array();
    auto const& solution_arr       =       solution_fab.array();
    auto const& upper_diag_arr     =     gain_coeff_fab.array();

    auto z_spacing_ptr = stretch_dz_dev.data();

    const int edge_comp = ResolveQuantityDiffusionPolicy(quantity_index, solveConfig.diffusionSettings).edge_comp;
    bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
    bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
    bool neumann_bottom  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::neumann);
    bool neumann_top  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::neumann);
    amrex::ignore_unused(first_order_extrap_bottom, first_order_extrap_top);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(first_order_extrap_bottom || neumann_bottom || use_SurfaceModel,
                                     "Unexpected lower BC for scalars used with implicit vertical diffusion");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(first_order_extrap_top || neumann_top,
                                     "Unexpected upper BC for scalars used with implicit vertical diffusion");

    const bool pinned_bottom_tke = (quantity_index == RhoTurbEnergy_comp) && (klo == domain.smallEnd(2)) &&
                         (solveConfig.turbSettings[level].rans_model == ClosureType::tkeTransport) &&
                         solveConfig.turbSettings[level].k_fixed_value_bc;

    const bool at_bottom_boundary = (klo == domain.smallEnd(2));
    const bool at_top_boundary = (khi == domain.bigEnd(2));

    Real implicit_step_scale = implicit_fraction * dt;

#ifdef AMREX_USE_GPU
    ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
#else
    for (int j(jlo); j<=jhi; ++j) {
        for (int i(ilo); i<=ihi; ++i) {
#endif
            Real rhoDiffusivity_lo, densityDiffusivity_hi;
            Real inv_stretched_dz, inv_spacing_lower, inv_spacing_upper;
            Real sub_diag, slope_frac, super_diag, inv_pivot;
            {
                getDensityDiffusivity(i, j, klo, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                            d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);

                inv_stretched_dz    = one / z_spacing_ptr[klo];
                inv_spacing_lower = inv_stretched_dz;
                inv_spacing_upper = two / (z_spacing_ptr[klo] + z_spacing_ptr[klo+1]);

                sub_diag      = zero;
                if (!at_bottom_boundary) {
                    inv_spacing_lower = two / (z_spacing_ptr[klo] + z_spacing_ptr[klo-1]);
                    sub_diag     = -implicit_step_scale * rhoDiffusivity_lo * inv_spacing_lower * inv_stretched_dz;
                }
                super_diag      = (pinned_bottom_tke) ? zero : -implicit_step_scale * densityDiffusivity_hi * inv_spacing_upper * inv_stretched_dz;
                slope_frac      = cell_values(i,j,klo,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one;

                source_vec_arr(i,j,klo) = cell_values(i,j,klo,n);
                if (!at_bottom_boundary) {
                    source_vec_arr(i,j,klo) -= sub_diag * (cell_values(i,j,klo-1,n) / cell_values(i,j,klo-1,ConsDensity_comp));
                } else if (pinned_bottom_tke) {
                } else if (use_SurfaceModel && scalar_vert_flux) {
                    source_vec_arr(i,j,klo) +=  implicit_step_scale * inv_stretched_dz * scalar_vert_flux(i,j,klo);
                } else if (neumann_bottom) {
                    source_vec_arr(i,j,klo) += -implicit_step_scale * inv_stretched_dz * rhoDiffusivity_lo * bc_gradient_vals[2];
                }

                source_vec_arr(i,j,klo)    /= slope_frac;
                upper_diag_arr(i,j,klo)  = super_diag / slope_frac;
            }

            for (int k(klo+1); k < khi; k++) {
                getDensityDiffusivity(i, j, k, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                            d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);

                inv_stretched_dz    = one / z_spacing_ptr[k];
                inv_spacing_lower = two / (z_spacing_ptr[k] + z_spacing_ptr[k-1]);
                inv_spacing_upper = two / (z_spacing_ptr[k] + z_spacing_ptr[k+1]);

                sub_diag      = -implicit_step_scale * rhoDiffusivity_lo * inv_spacing_lower * inv_stretched_dz;
                super_diag      = -implicit_step_scale * densityDiffusivity_hi * inv_spacing_upper * inv_stretched_dz;
                slope_frac      = cell_values(i,j,k,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,k-1));

                source_vec_arr(i,j,k)    = cell_values(i,j,k,n);

                source_vec_arr(i,j,k)    = (source_vec_arr(i,j,k) - sub_diag * source_vec_arr(i,j,k-1)) * inv_pivot;
                upper_diag_arr(i,j,k) = super_diag * inv_pivot;
            }

            {
                getDensityDiffusivity(i, j, khi, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                            d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);

                inv_stretched_dz    = one / z_spacing_ptr[khi];
                inv_spacing_lower = two / (z_spacing_ptr[khi] + z_spacing_ptr[khi-1]);
                inv_spacing_upper = inv_stretched_dz;

                sub_diag      = -implicit_step_scale * rhoDiffusivity_lo * inv_spacing_lower * inv_stretched_dz;
                super_diag      = zero;
                if (!at_top_boundary) {
                    inv_spacing_upper = two / (z_spacing_ptr[khi] + z_spacing_ptr[khi+1]);
                    super_diag     = -implicit_step_scale * densityDiffusivity_hi * inv_spacing_upper * inv_stretched_dz;
                }
                slope_frac      = cell_values(i,j,khi,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,khi-1));

                source_vec_arr(i,j,khi) = cell_values(i,j,khi,n);
                if (!at_top_boundary) {
                    source_vec_arr(i,j,khi) -= super_diag * (cell_values(i,j,khi+1,n) / cell_values(i,j,khi+1,ConsDensity_comp));
                } else if (neumann_top) {
                    source_vec_arr(i,j,khi) -= -implicit_step_scale * inv_stretched_dz * densityDiffusivity_hi * bc_gradient_vals[5];
                }

                solution_arr(i,j,khi) = (source_vec_arr(i,j,khi) - sub_diag * source_vec_arr(i,j,khi-1)) * inv_pivot;
            }

            for (int k(khi-1); k>=klo; --k) {
                solution_arr(i,j,k) = source_vec_arr(i,j,k) - upper_diag_arr(i,j,k) * solution_arr(i,j,k+1);
            }

            for (int k(klo); k<=khi; ++k) {
                cell_values(i,j,k,n) = cell_values(i,j,k,ConsDensity_comp) * solution_arr(i,j,k);
            }

#ifdef AMREX_USE_GPU
    });
#else
      }
    }
#endif
}

template <int stagger_axis>
void
SolveImplicitMomentumDiffusion_S (const Box& bx,
                        const Box& domain,
                        const int level,
                        const double implicit_timestep,
                        const Array4<const int >& column_extent_arr,
                        const Array4<const Real>& cell_values,
                        const Array4<      Real>& face_result_arr,
                        const Array4<const Real>& tau,
                        const Array4<const Real>& stress_adjust_arr,
                        const Gpu::DeviceVector<Real>& stretch_dz_dev,
                        const Array4<const Real>& visc_turb,
                        const SolverSettings &solveConfig,
                        const BCRec* edge_rec_ptr,
                        const bool use_SurfaceModel,
                        const Real implicit_fraction)
{
    BL_PROFILE_VAR("VertMomDiffProfile_S()",VertMomDiffProfile_S);

    Real dt = static_cast<Real>(implicit_timestep);

    DiffusionSettings dc = solveConfig.diffusionSettings;
    TurbulenceConfig tc = solveConfig.turbSettings[level];
    bool const_diff_mode  = (dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity);
    bool turbulence_on   = tc.use_eddy_diffusivity;
    Real visc_eff = (const_diff_mode) ? dc.shear_viscosity / dc.transport_ref_density
                            : dc.shear_viscosity;

    constexpr int ioff = (stagger_axis == 0) ? 1 : 0;
    constexpr int joff = (stagger_axis == 1) ? 1 : 0;

    int ilo = bx.smallEnd(0);
    int ihi = bx.bigEnd(0);
    int jlo = bx.smallEnd(1);
    int jhi = bx.bigEnd(1);
    int box_bottom_index = bx.smallEnd(2);
    int box_top_index = bx.bigEnd(2);
    amrex::ignore_unused(ilo, ihi, jlo, jhi);

    const int domain_vert_lo = domain.smallEnd(2);
    const int domain_k_hi = domain.bigEnd(2);

    amrex::FArrayBox source_vec_fab, solution_fab, gain_coeff_fab;
           source_vec_fab.resize(bx,1, amrex::The_Async_Arena());
          solution_fab.resize(bx,1, amrex::The_Async_Arena());
        gain_coeff_fab.resize(bx,1, amrex::The_Async_Arena());
    auto const& source_vec_arr        =        source_vec_fab.array();
    auto const& solution_arr       =       solution_fab.array();
    auto const& upper_diag_arr     =     gain_coeff_fab.array();

    auto z_spacing_ptr = stretch_dz_dev.data();

    int edge_comp = BoundaryFieldIds::x_vel_bc + stagger_axis;
    bool dirichlet_on_zlo  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir ||
                            edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive);
    bool dirichlet_on_zhi  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir ||
                            edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive);
    bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
    bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
    amrex::ignore_unused(first_order_extrap_bottom,first_order_extrap_top);

    AMREX_ASSERT_WITH_MESSAGE(first_order_extrap_bottom || dirichlet_on_zlo || use_SurfaceModel,
                              "Unexpected lower BC for momentum used with implicit vertical diffusion");
    AMREX_ASSERT_WITH_MESSAGE(first_order_extrap_top || dirichlet_on_zhi,
                              "Unexpected upper BC for momentum used with implicit vertical diffusion");

    Real implicit_step_scale = implicit_fraction * dt;

#ifdef AMREX_USE_GPU
    ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
#else
    for (int j(jlo); j<=jhi; ++j) {
      for (int i(ilo); i<=ihi; ++i) {
#endif

          const int klo = amrex::max(box_bottom_index, column_extent_arr(i-ioff,j-joff,0,0),
                                              column_extent_arr(i     ,j     ,0,0));
          const int khi = amrex::min(box_top_index, column_extent_arr(i-ioff,j-joff,0,1),
                                              column_extent_arr(i     ,j     ,0,1));

#ifdef AMREX_USE_GPU
          if (khi <= klo) { return; }
#else
          if (khi <= klo) { continue; }
#endif

          Real rho_face_impl, rhoDiffusivity_lo, densityDiffusivity_hi;
          Real inv_stretched_dz, inv_spacing_lower, inv_spacing_upper;
          Real sub_diag, slope_frac, super_diag, inv_pivot;
          {
              rho_face_impl = half_value * (cell_values(i,j,klo,ConsDensity_comp) + cell_values(i-ioff,j-joff,klo,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, klo, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);

              inv_stretched_dz    = one / z_spacing_ptr[klo];
              inv_spacing_lower = inv_stretched_dz;
              inv_spacing_upper = two / (z_spacing_ptr[klo] + z_spacing_ptr[klo+1]);

              sub_diag = zero;
              super_diag = -implicit_step_scale * densityDiffusivity_hi * inv_spacing_upper * inv_stretched_dz;

              source_vec_arr(i,j,klo) = face_result_arr(i,j,klo);

              if (klo != domain_vert_lo) {
                  inv_spacing_lower = two / (z_spacing_ptr[klo] + z_spacing_ptr[klo-1]);
                  sub_diag = -implicit_step_scale * rhoDiffusivity_lo * inv_spacing_lower * inv_stretched_dz;
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo)) * inv_stretched_dz;
                  const Real density_below_face = half_value * ( cell_values(i     ,j     ,klo-1,ConsDensity_comp)
                                                  + cell_values(i-ioff,j-joff,klo-1,ConsDensity_comp) );
                  source_vec_arr(i,j,klo) -= sub_diag * (face_result_arr(i,j,klo-1) / density_below_face);
              } else if (dirichlet_on_zlo) {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo)) * inv_stretched_dz;
                  const WallStencilWeights wc = WallDerivCoeffs(z_spacing_ptr[klo], z_spacing_ptr[klo+1]);
                  const Real inv_dz_below = one / z_spacing_ptr[klo];
                  sub_diag  = implicit_step_scale * rhoDiffusivity_lo * inv_dz_below * inv_stretched_dz * wc.wall_weight;
                  super_diag += implicit_step_scale * rhoDiffusivity_lo * inv_dz_below * inv_stretched_dz * wc.c_1;
                  const Real density_at_wall = half_value * ( cell_values(i     ,j     ,klo-1,ConsDensity_comp)
                                                 + cell_values(i-ioff,j-joff,klo-1,ConsDensity_comp) );
                  const Real wall_motion = face_result_arr(i,j,klo-1) / density_at_wall;
                  source_vec_arr(i,j,klo) -= sub_diag * wall_motion;
              } else if (use_SurfaceModel) {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - tau(i,j,klo)) * inv_stretched_dz;
                  source_vec_arr(i,j,klo) += implicit_step_scale * inv_stretched_dz * tau(i,j,klo);
              } else {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo)) * inv_stretched_dz;
              }

              slope_frac      = rho_face_impl - sub_diag - super_diag;
              inv_pivot = one;

              source_vec_arr(i,j,klo)    /= slope_frac;
              upper_diag_arr(i,j,klo)  = super_diag / slope_frac;
          }

          for (int k(klo+1); k < khi; k++) {
              rho_face_impl = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i-ioff,j-joff,k,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, k, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);

              inv_stretched_dz    = one / z_spacing_ptr[k];
              inv_spacing_lower = two / (z_spacing_ptr[k] + z_spacing_ptr[k-1]);
              inv_spacing_upper = two / (z_spacing_ptr[k] + z_spacing_ptr[k+1]);

              sub_diag      = -implicit_step_scale * rhoDiffusivity_lo * inv_spacing_lower * inv_stretched_dz;
              super_diag      = -implicit_step_scale * densityDiffusivity_hi * inv_spacing_upper * inv_stretched_dz;
              slope_frac      = rho_face_impl - sub_diag - super_diag;
              inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,k-1));

              source_vec_arr(i,j,k)    = face_result_arr(i,j,k);
              source_vec_arr(i,j,k)   += implicit_step_scale * (stress_adjust_arr(i,j,k+1) - stress_adjust_arr(i,j,k)) * inv_stretched_dz;

              source_vec_arr(i,j,k)    = (source_vec_arr(i,j,k) - sub_diag * source_vec_arr(i,j,k-1)) * inv_pivot;
              upper_diag_arr(i,j,k) = super_diag * inv_pivot;
          }

          {
              rho_face_impl = half_value * (cell_values(i,j,khi,ConsDensity_comp) + cell_values(i-ioff,j-joff,khi,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, khi, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);

              inv_stretched_dz    = one / z_spacing_ptr[khi];
              inv_spacing_lower = two / (z_spacing_ptr[khi] + z_spacing_ptr[khi-1]);
              inv_spacing_upper = inv_stretched_dz;

              sub_diag = -implicit_step_scale * rhoDiffusivity_lo * inv_spacing_lower * inv_stretched_dz;
              super_diag = zero;

              source_vec_arr(i,j,khi)  = face_result_arr(i,j,khi);
              source_vec_arr(i,j,khi) += implicit_step_scale * (stress_adjust_arr(i,j,khi+1) - stress_adjust_arr(i,j,khi)) * inv_stretched_dz;

              if (khi != domain_k_hi) {
                  inv_spacing_upper = two / (z_spacing_ptr[khi] + z_spacing_ptr[khi+1]);
                  super_diag = -implicit_step_scale * densityDiffusivity_hi * inv_spacing_upper * inv_stretched_dz;
                  const Real density_above_face = half_value * ( cell_values(i     ,j     ,khi+1,ConsDensity_comp)
                                                  + cell_values(i-ioff,j-joff,khi+1,ConsDensity_comp) );
                  source_vec_arr(i,j,khi) -= super_diag * (face_result_arr(i,j,khi+1) / density_above_face);
              } else if (dirichlet_on_zhi) {
                  const WallStencilWeights wc = WallDerivCoeffs(z_spacing_ptr[khi], z_spacing_ptr[khi-1]);
                  const Real inv_dz_below = one / z_spacing_ptr[khi];
                  super_diag  = implicit_step_scale * densityDiffusivity_hi * inv_dz_below * inv_stretched_dz * wc.wall_weight;
                  sub_diag += implicit_step_scale * densityDiffusivity_hi * inv_dz_below * inv_stretched_dz * wc.c_1;
                  const Real density_at_wall = half_value * ( cell_values(i     ,j     ,khi+1,ConsDensity_comp)
                                                 + cell_values(i-ioff,j-joff,khi+1,ConsDensity_comp) );
                  const Real wall_motion = face_result_arr(i,j,khi+1) / density_at_wall;
                  source_vec_arr(i,j,khi) -= super_diag * wall_motion;
              }

              slope_frac      = rho_face_impl - sub_diag - super_diag;
              inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,khi-1));

              solution_arr(i,j,khi) = (source_vec_arr(i,j,khi) - sub_diag * source_vec_arr(i,j,khi-1)) * inv_pivot;
          }

          for (int k(khi-1); k>=klo; --k) {
              solution_arr(i,j,k) = source_vec_arr(i,j,k) - upper_diag_arr(i,j,k) * solution_arr(i,j,k+1);
          }

          for (int k(klo); k<=khi; ++k) {
              rho_face_impl = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i-ioff,j-joff,k,ConsDensity_comp));
              face_result_arr(i,j,k) = rho_face_impl * solution_arr(i,j,k);
          }

#ifdef AMREX_USE_GPU
    });
#else
      }
    }
#endif
}

#define INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(FACE_AXIS) \
    template void SolveImplicitMomentumDiffusion_S<FACE_AXIS> ( \
        const Box&, \
        const Box&, \
        const int, \
        const double, \
        const Array4<const int >&, \
        const Array4<const Real>&, \
        const Array4<      Real>&, \
        const Array4<const Real>&, \
        const Array4<const Real>&, \
        const Gpu::DeviceVector<Real>&, \
        const Array4<const Real>&, \
        const SolverSettings&, \
        const BCRec*, \
        const bool, \
        const Real);
INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(0)
INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(1)
#undef INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG

void
ComputeImplicitRefluxFlux_S (const Box& bx,
                                 const Box& domain,
                                 const int level,
                                 const int n,
                                 const Real implicit_fraction,
                                 const Array4<const Real>& cell_values,
                                 const Gpu::DeviceVector<Real>& stretch_dz_dev,
                                 const Array4<const Real>& visc_turb,
                                 const SolverSettings& solveConfig,
                                 const Array4<const Real>& mf_scale_x,
                                 const Array4<const Real>& mf_scale_y,
                                 const Array4<      Real>& zflux)
{
#include "ATMSIM_SetupVertDiff.H"
    const int quantity_index  = n;
    const int prim_var_index = quantity_index - 1;
    const int prim_scalar_index = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ? PrimTracer_comp : prim_var_index;
    const int khi = bx.bigEnd(2);
    auto z_spacing_ptr = stretch_dz_dev.data();

    ParallelFor(surroundingNodes(bx,2), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (k == dom_lo.z || k == dom_hi.z+1) { zflux(i,j,k) = zero; return; }
        Real rhoDiffusivity_lo, densityDiffusivity_hi;
        const int kc = (k <= khi) ? k : k-1;
        getDensityDiffusivity(i, j, kc, rhoDiffusivity_lo, densityDiffusivity_hi, cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                    d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);
        const Real rho_visc = (k <= khi) ? rhoDiffusivity_lo : densityDiffusivity_hi;
        const Real inv_center_spacing = two / (z_spacing_ptr[k] + z_spacing_ptr[k-1]);
        const Real phi_hi = cell_values(i,j,k  ,n) / cell_values(i,j,k  ,ConsDensity_comp);
        const Real phi_lo = cell_values(i,j,k-1,n) / cell_values(i,j,k-1,ConsDensity_comp);
        const Real G = -implicit_fraction * rho_visc * inv_center_spacing * (phi_hi - phi_lo);
        zflux(i,j,k) = G / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
    });
}

namespace {
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void
TerrainMetricCellCoeffs (int i, int j, int k, int domain_vert_lo, int domain_k_hi,
                           Real& terrain_metric_lower, Real& terrain_metric_upper,
                           const Array4<const Real>& cell_values,
                           const Array4<const Real>& visc_turb,
                           const Real mol_diffusion_rate, const int eddy_horiz_index,
                           bool const_diff_mode, bool turbulence_on,
                           const Array4<const Real>& z_node_heights,
                           const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                           const Array4<const Real>& mf_scale_x,
                           const Array4<const Real>& mf_scale_y) noexcept
{
    terrain_metric_lower = zero;
    terrain_metric_upper = zero;
    const Real mx = mf_scale_x(i,j,0);
    const Real my = mf_scale_y(i,j,0);
    for (int side = 0; side < 2; ++side) {
        const int kf = k + side;
        if (!TerrainMetricInteriorFace(kf, domain_vert_lo, domain_k_hi)) { continue; }
        Real kh = (const_diff_mode) ? half_value * (cell_values(i,j,kf,ConsDensity_comp) + cell_values(i,j,kf-1,ConsDensity_comp)) * mol_diffusion_rate
                            : mol_diffusion_rate;
        if (turbulence_on) {
            kh += half_value * (visc_turb(i,j,kf,eddy_horiz_index) + visc_turb(i,j,kf-1,eddy_horiz_index));
        }
        const Real h_xi  = Compute_scale_xi_AtKface (i,j,kf,reciprocalSpacing,z_node_heights);
        const Real h_eta = Compute_scale_eta_AtKface(i,j,kf,reciprocalSpacing,z_node_heights);
        const Real metric = kh * TerrainMetricCellFactor(h_xi, h_eta, mx, my);
        if (side == 0) { terrain_metric_lower = metric; } else { terrain_metric_upper = metric; }
    }
}
}

void
SolveImplicitScalarDiffusion_T (const Box& bx,
                          const Box& domain,
                          const int level,
                          const int n,
                          const double implicit_timestep,
                          const GpuArray<Real, AMREX_SPACEDIM*2>& bc_gradient_vals,
                          const Array4<      Real>& cell_values,
                          const Array4<const Real>& z_node_heights,
                          const Array4<const Real>& detJ,
                          const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                          const Array4<const Real>& scalar_vert_flux,
                          const Array4<const Real>& visc_turb,
                          const SolverSettings& solveConfig,
                          const BCRec* edge_rec_ptr,
                          const bool use_SurfaceModel,
                          const Real implicit_fraction,
                          const Array4<const Real>& mf_scale_x,
                          const Array4<const Real>& mf_scale_y,
                          const bool terrain_implicit)
{
    BL_PROFILE_VAR("VertStateDiffProfile_T()",VertStateDiffProfile_T);

    Real dt = static_cast<Real>(implicit_timestep);

#include "ATMSIM_SetupVertDiff.H"
    const int quantity_index  = n;
    const int prim_var_index = quantity_index - 1;
    const int prim_scalar_index = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ? PrimTracer_comp : prim_var_index;

    const int eddy_horiz_index =
        ResolveQuantityDiffusionPolicy(quantity_index, solveConfig.diffusionSettings).coefficients.eddy_horiz_index;
    const int domain_vert_lo = domain.smallEnd(2);
    const int domain_k_hi = domain.bigEnd(2);

    int ilo = bx.smallEnd(0);
    int ihi = bx.bigEnd(0);
    int jlo = bx.smallEnd(1);
    int jhi = bx.bigEnd(1);
    int klo = bx.smallEnd(2);
    int khi = bx.bigEnd(2);
    amrex::ignore_unused(ilo, ihi, jlo, jhi);


    amrex::FArrayBox source_vec_fab, solution_fab, gain_coeff_fab;
           source_vec_fab.resize(bx,1, amrex::The_Async_Arena());
          solution_fab.resize(bx,1, amrex::The_Async_Arena());
        gain_coeff_fab.resize(bx,1, amrex::The_Async_Arena());
    auto const& source_vec_arr        =        source_vec_fab.array();
    auto const& solution_arr       =       solution_fab.array();
    auto const& upper_diag_arr     =     gain_coeff_fab.array();

    Real inv_stretched_dz = reciprocalSpacing[2];

    const int edge_comp = ResolveQuantityDiffusionPolicy(quantity_index, solveConfig.diffusionSettings).edge_comp;
    bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
    bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
    bool neumann_bottom  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::neumann);
    bool neumann_top  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::neumann);
    amrex::ignore_unused(first_order_extrap_bottom, first_order_extrap_top);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(first_order_extrap_bottom || neumann_bottom || use_SurfaceModel,
                                     "Unexpected lower BC for scalars used with implicit vertical diffusion");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(first_order_extrap_top || neumann_top,
                                     "Unexpected upper BC for scalars used with implicit vertical diffusion");

    const bool pinned_bottom_tke = (quantity_index == RhoTurbEnergy_comp) && (klo == domain.smallEnd(2)) &&
                         (solveConfig.turbSettings[level].rans_model == ClosureType::tkeTransport) &&
                         solveConfig.turbSettings[level].k_fixed_value_bc;

    const bool at_bottom_boundary = (klo == domain.smallEnd(2));
    const bool at_top_boundary = (khi == domain.bigEnd(2));

    Real implicit_step_scale = implicit_fraction * dt * inv_stretched_dz;

#ifdef AMREX_USE_GPU
    ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
#else
    for (int j(jlo); j<=jhi; ++j) {
        for (int i(ilo); i<=ihi; ++i) {
#endif

            Real rhoDiffusivity_lo, densityDiffusivity_hi;
            Real zeta_spacing_lower, zeta_spacing_upper;
            Real sub_diag, slope_frac, super_diag, inv_pivot;

            auto load_face_diffusivities = [&] (int kc, Real& metric_lower, Real& metric_upper)
            {
                getDensityDiffusivity(i, j, kc, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                            d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);
                if (terrain_implicit) {
                    const Real mol_diffusion_rate = d_effective_diffusivity[prim_scalar_index];
                    TerrainMetricCellCoeffs(i, j, kc, domain_vert_lo, domain_k_hi, metric_lower, metric_upper,
                                              cell_values, visc_turb, mol_diffusion_rate, eddy_horiz_index,
                                              const_diff_mode, turbulence_on, z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y);
                }
            };

            {
                Real terrain_metric_lower = zero, terrain_metric_upper = zero;
                load_face_diffusivities(klo, terrain_metric_lower, terrain_metric_upper);

                zeta_spacing_upper = Compute_scale_zeta_AtKface(i,j,klo+1,reciprocalSpacing,z_node_heights);

                sub_diag      = zero;
                if (!at_bottom_boundary) {
                    zeta_spacing_lower = Compute_scale_zeta_AtKface(i,j,klo,reciprocalSpacing,z_node_heights);
                    sub_diag         = -implicit_step_scale * (rhoDiffusivity_lo + terrain_metric_lower) * inv_stretched_dz / zeta_spacing_lower;
                }
                super_diag      = (pinned_bottom_tke) ? zero : -implicit_step_scale * (densityDiffusivity_hi + terrain_metric_upper) * inv_stretched_dz / zeta_spacing_upper;
                slope_frac      = detJ(i,j,klo) * cell_values(i,j,klo,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one;

                source_vec_arr(i,j,klo) = detJ(i,j,klo) * cell_values(i,j,klo,n);
                if (!at_bottom_boundary) {
                    source_vec_arr(i,j,klo) -= sub_diag * (cell_values(i,j,klo-1,n) / cell_values(i,j,klo-1,ConsDensity_comp));
                } else if (pinned_bottom_tke) {
                } else if (use_SurfaceModel && scalar_vert_flux) {
                    source_vec_arr(i,j,klo) +=  implicit_step_scale * scalar_vert_flux(i,j,klo);
                } else if (neumann_bottom) {
                    source_vec_arr(i,j,klo) += -implicit_step_scale * rhoDiffusivity_lo * bc_gradient_vals[2];
                }

                source_vec_arr(i,j,klo)    /= slope_frac;
                upper_diag_arr(i,j,klo)  = super_diag / slope_frac;
            }

            for (int k(klo+1); k < khi; k++) {
                Real terrain_metric_lower = zero, terrain_metric_upper = zero;
                load_face_diffusivities(k, terrain_metric_lower, terrain_metric_upper);

                zeta_spacing_lower = Compute_scale_zeta_AtKface(i,j,k  ,reciprocalSpacing,z_node_heights);
                zeta_spacing_upper = Compute_scale_zeta_AtKface(i,j,k+1,reciprocalSpacing,z_node_heights);

                sub_diag      = -implicit_step_scale * (rhoDiffusivity_lo + terrain_metric_lower) * inv_stretched_dz / zeta_spacing_lower;
                super_diag      = -implicit_step_scale * (densityDiffusivity_hi + terrain_metric_upper) * inv_stretched_dz / zeta_spacing_upper;
                slope_frac      = detJ(i,j,k) * cell_values(i,j,k,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,k-1));

                source_vec_arr(i,j,k)    = detJ(i,j,k) * cell_values(i,j,k,n);

                source_vec_arr(i,j,k)    = (source_vec_arr(i,j,k) - sub_diag * source_vec_arr(i,j,k-1)) * inv_pivot;
                upper_diag_arr(i,j,k) = super_diag * inv_pivot;
            }

            {
                Real terrain_metric_lower = zero, terrain_metric_upper = zero;
                load_face_diffusivities(khi, terrain_metric_lower, terrain_metric_upper);

                zeta_spacing_lower = Compute_scale_zeta_AtKface(i,j,khi  ,reciprocalSpacing,z_node_heights);

                sub_diag      = -implicit_step_scale * (rhoDiffusivity_lo + terrain_metric_lower) * inv_stretched_dz / zeta_spacing_lower;
                super_diag      = zero;
                if (!at_top_boundary) {
                    zeta_spacing_upper = Compute_scale_zeta_AtKface(i,j,khi+1,reciprocalSpacing,z_node_heights);
                    super_diag         = -implicit_step_scale * (densityDiffusivity_hi + terrain_metric_upper) * inv_stretched_dz / zeta_spacing_upper;
                }
                slope_frac      = detJ(i,j,khi) * cell_values(i,j,khi,ConsDensity_comp) - sub_diag - super_diag;
                inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,khi-1));

                source_vec_arr(i,j,khi) = detJ(i,j,khi) * cell_values(i,j,khi,n);
                if (!at_top_boundary) {
                    source_vec_arr(i,j,khi) -= super_diag * (cell_values(i,j,khi+1,n) / cell_values(i,j,khi+1,ConsDensity_comp));
                } else if (neumann_top) {
                    source_vec_arr(i,j,khi) -= -implicit_step_scale * densityDiffusivity_hi * bc_gradient_vals[5];
                }

                solution_arr(i,j,khi) = (source_vec_arr(i,j,khi) - sub_diag * source_vec_arr(i,j,khi-1)) * inv_pivot;
            }

            for (int k(khi-1); k>=klo; --k) {
                solution_arr(i,j,k) = source_vec_arr(i,j,k) - upper_diag_arr(i,j,k) * solution_arr(i,j,k+1);
            }

            for (int k(klo); k<=khi; ++k) {
                cell_values(i,j,k,n) = cell_values(i,j,k,ConsDensity_comp) * solution_arr(i,j,k);
            }

#ifdef AMREX_USE_GPU
    });
#else
      }
    }
#endif
}

namespace {
template <int stagger_axis>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void
TerrainMetricFaceCoeffs (int i, int j, int k, int domain_vert_lo, int domain_k_hi,
                        Real& terrain_metric_lower, Real& terrain_metric_upper,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& visc_turb,
                        const Real visc_eff, bool const_diff_mode, bool turbulence_on,
                        const Array4<const Real>& z_node_heights,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const Array4<const Real>& mf_x,
                        const Array4<const Real>& mf_y) noexcept
{
    terrain_metric_lower = zero;
    terrain_metric_upper = zero;

    constexpr int ioff = (stagger_axis == 0) ? 1 : 0;
    constexpr int joff = (stagger_axis == 1) ? 1 : 0;
    Real diff_coef_lower, diff_coef_upper;
    getDensityDiffusivityForFaces(i, j, k, ioff, joff, diff_coef_lower, diff_coef_upper,
                        cell_values, visc_turb, visc_eff, const_diff_mode, turbulence_on, EddyCoeffIds::Viscosity_h);
    const Real mx = mf_x(i,j,0);
    const Real my = mf_y(i,j,0);
    if (TerrainMetricInteriorFace(k, domain_vert_lo, domain_k_hi)) {
        const Real h_xi  = (stagger_axis == 0) ? Eval_metric_xi_J_edge (i,j,k,reciprocalSpacing,z_node_heights)
                                          : Eval_metric_xi_I_edge (i,j,k,reciprocalSpacing,z_node_heights);
        const Real h_eta = (stagger_axis == 0) ? Eval_metric_eta_J_edge(i,j,k,reciprocalSpacing,z_node_heights)
                                          : Eval_metric_eta_I_edge(i,j,k,reciprocalSpacing,z_node_heights);
        terrain_metric_lower = diff_coef_lower * MomTerrainWeight(stagger_axis, h_xi, h_eta, mx, my);
    }
    if (TerrainMetricInteriorFace(k+1, domain_vert_lo, domain_k_hi)) {
        const Real h_xi  = (stagger_axis == 0) ? Eval_metric_xi_J_edge (i,j,k+1,reciprocalSpacing,z_node_heights)
                                          : Eval_metric_xi_I_edge (i,j,k+1,reciprocalSpacing,z_node_heights);
        const Real h_eta = (stagger_axis == 0) ? Eval_metric_eta_J_edge(i,j,k+1,reciprocalSpacing,z_node_heights)
                                          : Eval_metric_eta_I_edge(i,j,k+1,reciprocalSpacing,z_node_heights);
        terrain_metric_upper = diff_coef_upper * MomTerrainWeight(stagger_axis, h_xi, h_eta, mx, my);
    }
}

template <int stagger_axis>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
FaceZetaMetric (int i, int j, int k,
              const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
              const Array4<const Real>& z_node_heights) noexcept
{
    if constexpr (stagger_axis == 0) { return Compute_metric_zeta_EdgeJ(i,j,k,reciprocalSpacing,z_node_heights); }
    else { return Compute_metric_zeta_EdgeI(i,j,k,reciprocalSpacing,z_node_heights); }
}

template <int stagger_axis>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
FaceCellThickness (int i, int j, int k, const Array4<const Real>& z_node_heights) noexcept
{
    if constexpr (stagger_axis == 0) {
        return half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1)
                        - z_node_heights(i,j,k  ) - z_node_heights(i,j+1,k  ) );
    } else {
        return half_value * ( z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1)
                        - z_node_heights(i,j,k  ) - z_node_heights(i+1,j,k  ) );
    }
}
}

template <int stagger_axis>
void
SolveImplicitMomentumDiffusion_T (const Box& bx,
                        const Box& domain,
                        const int level,
                        const double implicit_timestep,
                        const Array4<const int >& column_extent_arr,
                        const Array4<const Real>& cell_values,
                        const Array4<      Real>& face_result_arr,
                        const Array4<const Real>& tau,
                        const Array4<const Real>& stress_adjust_arr,
                        const Array4<const Real>& z_node_heights,
                        const Array4<const Real>& detJ,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const Array4<const Real>& visc_turb,
                        const SolverSettings &solveConfig,
                        const BCRec* edge_rec_ptr,
                        const bool use_SurfaceModel,
                        const Real implicit_fraction,
                        const Array4<const Real>& mf_x,
                        const Array4<const Real>& mf_y,
                        const bool terrain_implicit)
{
    BL_PROFILE_VAR("VertMomDiffProfile_T()",VertMomDiffProfile_T);

    Real dt = static_cast<Real>(implicit_timestep);

    DiffusionSettings dc = solveConfig.diffusionSettings;
    TurbulenceConfig tc = solveConfig.turbSettings[level];
    bool const_diff_mode  = (dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity);
    bool turbulence_on   = tc.use_eddy_diffusivity;
    Real visc_eff = (const_diff_mode) ? dc.shear_viscosity / dc.transport_ref_density
                            : dc.shear_viscosity;

    constexpr int ioff = (stagger_axis == 0) ? 1 : 0;
    constexpr int joff = (stagger_axis == 1) ? 1 : 0;

    int ilo = bx.smallEnd(0);
    int ihi = bx.bigEnd(0);
    int jlo = bx.smallEnd(1);
    int jhi = bx.bigEnd(1);
    int box_bottom_index = bx.smallEnd(2);
    int box_top_index = bx.bigEnd(2);
    amrex::ignore_unused(ilo, ihi, jlo, jhi);

    const int domain_vert_lo = domain.smallEnd(2);
    const int domain_k_hi = domain.bigEnd(2);

    amrex::FArrayBox source_vec_fab, solution_fab, gain_coeff_fab;
           source_vec_fab.resize(bx,1, amrex::The_Async_Arena());
          solution_fab.resize(bx,1, amrex::The_Async_Arena());
        gain_coeff_fab.resize(bx,1, amrex::The_Async_Arena());
    auto const& source_vec_arr        =        source_vec_fab.array();
    auto const& solution_arr       =       solution_fab.array();
    auto const& upper_diag_arr     =     gain_coeff_fab.array();

    Real inv_stretched_dz = reciprocalSpacing[2];

    int edge_comp = BoundaryFieldIds::x_vel_bc + stagger_axis;
    bool dirichlet_on_zlo  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir ||
                            edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive);
    bool dirichlet_on_zhi  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir ||
                            edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive);
    bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
    bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
    amrex::ignore_unused(first_order_extrap_bottom,first_order_extrap_top);

    AMREX_ASSERT_WITH_MESSAGE(first_order_extrap_bottom || dirichlet_on_zlo || use_SurfaceModel,
                              "Unexpected lower BC for momentum used with implicit vertical diffusion");
    AMREX_ASSERT_WITH_MESSAGE(first_order_extrap_top || dirichlet_on_zhi,
                              "Unexpected upper BC for momentum used with implicit vertical diffusion");

    Real implicit_step_scale = implicit_fraction * dt * inv_stretched_dz;

#ifdef AMREX_USE_GPU
    ParallelFor(makeSlab(bx,2,0), [=] AMREX_GPU_DEVICE (int i, int j, int)
    {
#else
    for (int j(jlo); j<=jhi; ++j) {
      for (int i(ilo); i<=ihi; ++i) {
#endif

          const int klo = amrex::max(box_bottom_index, column_extent_arr(i-ioff,j-joff,0,0),
                                              column_extent_arr(i     ,j     ,0,0));
          const int khi = amrex::min(box_top_index, column_extent_arr(i-ioff,j-joff,0,1),
                                              column_extent_arr(i     ,j     ,0,1));

#ifdef AMREX_USE_GPU
          if (khi <= klo) { return; }
#else
          if (khi <= klo) { continue; }
#endif

          Real rho_face_impl, rhoDiffusivity_lo, densityDiffusivity_hi;
          Real face_jacobian, zeta_spacing_lower, zeta_spacing_upper;
          Real sub_diag, slope_frac, super_diag, inv_pivot;
          {
              face_jacobian = half_value * (detJ(i,j,klo) + detJ(i-ioff,j-joff,klo));
              rho_face_impl  = half_value * (cell_values(i,j,klo,ConsDensity_comp) + cell_values(i-ioff,j-joff,klo,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, klo, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);
              Real terrain_metric_lower = zero, terrain_metric_upper = zero;
              if (terrain_implicit) {
                  TerrainMetricFaceCoeffs<stagger_axis>(i, j, klo, domain_vert_lo, domain_k_hi, terrain_metric_lower, terrain_metric_upper,
                                                  cell_values, visc_turb, visc_eff, const_diff_mode, turbulence_on,
                                                  z_node_heights, reciprocalSpacing, mf_x, mf_y);
              }

              zeta_spacing_lower = FaceZetaMetric<stagger_axis>(i,j,klo,reciprocalSpacing,z_node_heights);
              zeta_spacing_upper = FaceZetaMetric<stagger_axis>(i,j,klo+1,reciprocalSpacing,z_node_heights);

              sub_diag = zero;
              super_diag = -implicit_step_scale * (densityDiffusivity_hi + terrain_metric_upper) * inv_stretched_dz / zeta_spacing_upper;

              source_vec_arr(i,j,klo) = face_jacobian * face_result_arr(i,j,klo);

              if (klo != domain_vert_lo) {
                  sub_diag = -implicit_step_scale * (rhoDiffusivity_lo + terrain_metric_lower) * inv_stretched_dz / zeta_spacing_lower;
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo));
                  const Real density_below_face = half_value * ( cell_values(i     ,j     ,klo-1,ConsDensity_comp)
                                                  + cell_values(i-ioff,j-joff,klo-1,ConsDensity_comp) );
                  source_vec_arr(i,j,klo) -= sub_diag * (face_result_arr(i,j,klo-1) / density_below_face);
              } else if (dirichlet_on_zlo) {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo));
                  const Real dz0 = FaceCellThickness<stagger_axis>(i, j, klo  , z_node_heights);
                  const Real dz1 = FaceCellThickness<stagger_axis>(i, j, klo+1, z_node_heights);
                  const WallStencilWeights wc = WallDerivCoeffs(dz0, dz1);
                  const Real inv_dz_below = one / dz0;
                  sub_diag  = implicit_step_scale * rhoDiffusivity_lo * inv_dz_below * wc.wall_weight;
                  super_diag += implicit_step_scale * rhoDiffusivity_lo * inv_dz_below * wc.c_1;
                  const Real density_at_wall = half_value * ( cell_values(i     ,j     ,klo-1,ConsDensity_comp)
                                                 + cell_values(i-ioff,j-joff,klo-1,ConsDensity_comp) );
                  const Real wall_motion = face_result_arr(i,j,klo-1) / density_at_wall;
                  source_vec_arr(i,j,klo) -= sub_diag * wall_motion;
              } else if (use_SurfaceModel) {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - tau(i,j,klo));
                  source_vec_arr(i,j,klo) += implicit_step_scale * tau(i,j,klo);
              } else {
                  source_vec_arr(i,j,klo) += implicit_step_scale * (stress_adjust_arr(i,j,klo+1) - stress_adjust_arr(i,j,klo));
              }

              slope_frac      = face_jacobian * rho_face_impl - sub_diag - super_diag;
              inv_pivot = one;

              source_vec_arr(i,j,klo)    /= slope_frac;
              upper_diag_arr(i,j,klo)  = super_diag / slope_frac;
          }

          for (int k(klo+1); k < khi; k++) {
              face_jacobian = half_value * (detJ(i,j,k) + detJ(i-ioff,j-joff,k));
              rho_face_impl  = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i-ioff,j-joff,k,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, k, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);
              Real terrain_metric_lower = zero, terrain_metric_upper = zero;
              if (terrain_implicit) {
                  TerrainMetricFaceCoeffs<stagger_axis>(i, j, k, domain_vert_lo, domain_k_hi, terrain_metric_lower, terrain_metric_upper,
                                                  cell_values, visc_turb, visc_eff, const_diff_mode, turbulence_on,
                                                  z_node_heights, reciprocalSpacing, mf_x, mf_y);
              }

              zeta_spacing_lower = FaceZetaMetric<stagger_axis>(i,j,k,reciprocalSpacing,z_node_heights);
              zeta_spacing_upper = FaceZetaMetric<stagger_axis>(i,j,k+1,reciprocalSpacing,z_node_heights);

              sub_diag      = -implicit_step_scale * (rhoDiffusivity_lo + terrain_metric_lower) * inv_stretched_dz / zeta_spacing_lower;
              super_diag      = -implicit_step_scale * (densityDiffusivity_hi + terrain_metric_upper) * inv_stretched_dz / zeta_spacing_upper;
              slope_frac      = face_jacobian * rho_face_impl - sub_diag - super_diag;
              inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,k-1));

              source_vec_arr(i,j,k)    = face_jacobian * face_result_arr(i,j,k);
              source_vec_arr(i,j,k)   += implicit_step_scale * (stress_adjust_arr(i,j,k+1) - stress_adjust_arr(i,j,k));

              source_vec_arr(i,j,k)    = (source_vec_arr(i,j,k) - sub_diag * source_vec_arr(i,j,k-1)) * inv_pivot;
              upper_diag_arr(i,j,k) = super_diag * inv_pivot;
          }

          {
              face_jacobian = half_value * (detJ(i,j,khi) + detJ(i-ioff,j-joff,khi));
              rho_face_impl  = half_value * (cell_values(i,j,khi,ConsDensity_comp) + cell_values(i-ioff,j-joff,khi,ConsDensity_comp));
              getDensityDiffusivityForFaces(i, j, khi, ioff, joff, rhoDiffusivity_lo, densityDiffusivity_hi,
                                  cell_values, visc_turb, visc_eff,
                                  const_diff_mode, turbulence_on);
              Real terrain_metric_lower = zero, terrain_metric_upper = zero;
              if (terrain_implicit) {
                  TerrainMetricFaceCoeffs<stagger_axis>(i, j, khi, domain_vert_lo, domain_k_hi, terrain_metric_lower, terrain_metric_upper,
                                                  cell_values, visc_turb, visc_eff, const_diff_mode, turbulence_on,
                                                  z_node_heights, reciprocalSpacing, mf_x, mf_y);
              }

              zeta_spacing_lower = FaceZetaMetric<stagger_axis>(i,j,khi,reciprocalSpacing,z_node_heights);
              zeta_spacing_upper = FaceZetaMetric<stagger_axis>(i,j,khi+1,reciprocalSpacing,z_node_heights);

              sub_diag = -implicit_step_scale * (rhoDiffusivity_lo + terrain_metric_lower) * inv_stretched_dz / zeta_spacing_lower;
              super_diag = zero;

              source_vec_arr(i,j,khi)  = face_jacobian * face_result_arr(i,j,khi);
              source_vec_arr(i,j,khi) += implicit_step_scale * (stress_adjust_arr(i,j,khi+1) - stress_adjust_arr(i,j,khi));

              if (khi != domain_k_hi) {
                  super_diag = -implicit_step_scale * (densityDiffusivity_hi + terrain_metric_upper) * inv_stretched_dz / zeta_spacing_upper;
                  const Real density_above_face = half_value * ( cell_values(i     ,j     ,khi+1,ConsDensity_comp)
                                                  + cell_values(i-ioff,j-joff,khi+1,ConsDensity_comp) );
                  source_vec_arr(i,j,khi) -= super_diag * (face_result_arr(i,j,khi+1) / density_above_face);
              } else if (dirichlet_on_zhi) {
                  const Real dz0 = FaceCellThickness<stagger_axis>(i, j, khi  , z_node_heights);
                  const Real dz1 = FaceCellThickness<stagger_axis>(i, j, khi-1, z_node_heights);
                  const WallStencilWeights wc = WallDerivCoeffs(dz0, dz1);
                  const Real inv_dz_below = one / dz0;
                  super_diag  = implicit_step_scale * densityDiffusivity_hi * inv_dz_below * wc.wall_weight;
                  sub_diag += implicit_step_scale * densityDiffusivity_hi * inv_dz_below * wc.c_1;
                  const Real density_at_wall = half_value * ( cell_values(i     ,j     ,khi+1,ConsDensity_comp)
                                                 + cell_values(i-ioff,j-joff,khi+1,ConsDensity_comp) );
                  const Real wall_motion = face_result_arr(i,j,khi+1) / density_at_wall;
                  source_vec_arr(i,j,khi) -= super_diag * wall_motion;
              }

              slope_frac      = face_jacobian * rho_face_impl - sub_diag - super_diag;
              inv_pivot = one / (slope_frac - sub_diag * upper_diag_arr(i,j,khi-1));

              solution_arr(i,j,khi) = (source_vec_arr(i,j,khi) - sub_diag * source_vec_arr(i,j,khi-1)) * inv_pivot;
          }

          for (int k(khi-1); k>=klo; --k) {
              solution_arr(i,j,k) = source_vec_arr(i,j,k) - upper_diag_arr(i,j,k) * solution_arr(i,j,k+1);
          }

          for (int k(klo); k<=khi; ++k) {
              rho_face_impl = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i-ioff,j-joff,k,ConsDensity_comp));
              face_result_arr(i,j,k) = rho_face_impl * solution_arr(i,j,k);
          }

#ifdef AMREX_USE_GPU
    });
#else
      }
    }
#endif
}

#define INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(FACE_AXIS) \
    template void SolveImplicitMomentumDiffusion_T<FACE_AXIS> ( \
        const Box&, \
        const Box&, \
        const int, \
        const double, \
        const Array4<const int >&, \
        const Array4<const Real>&, \
        const Array4<      Real>&, \
        const Array4<const Real>&, \
        const Array4<const Real>&, \
        const Array4<const Real>&, \
        const Array4<const Real>&, \
        const GpuArray<Real, AMREX_SPACEDIM>&, \
        const Array4<const Real>&, \
        const SolverSettings&, \
        const BCRec*, \
        const bool, \
        const Real, \
        const Array4<const Real>&, \
        const Array4<const Real>&, \
        const bool);
INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(0)
INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG(1)
#undef INSTANTIATE_IMPLICIT_DIFF_MOM_TRIDIAG

void
ComputeImplicitRefluxFlux_T (const Box& bx,
                                 const Box& domain,
                                 const int level,
                                 const int n,
                                 const Real implicit_fraction,
                                 const Array4<const Real>& cell_values,
                                 const Array4<const Real>& z_node_heights,
                                 const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                 const Array4<const Real>& visc_turb,
                                 const SolverSettings& solveConfig,
                                 const Array4<const Real>& mf_scale_x,
                                 const Array4<const Real>& mf_scale_y,
                                 const bool terrain_implicit,
                                 const Array4<      Real>& zflux)
{
#include "ATMSIM_SetupVertDiff.H"
    const int quantity_index  = n;
    const int prim_var_index = quantity_index - 1;
    const int prim_scalar_index = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ? PrimTracer_comp : prim_var_index;
    const int eddy_horiz_index =
        ResolveQuantityDiffusionPolicy(quantity_index, solveConfig.diffusionSettings).coefficients.eddy_horiz_index;
    const int domain_vert_lo = domain.smallEnd(2);
    const int domain_k_hi = domain.bigEnd(2);
    const int khi = bx.bigEnd(2);
    const Real inv_stretched_dz = reciprocalSpacing[2];

    ParallelFor(surroundingNodes(bx,2), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if (k == dom_lo.z || k == dom_hi.z+1) { zflux(i,j,k) = zero; return; }
        Real rhoDiffusivity_lo, densityDiffusivity_hi;
        const int kc = (k <= khi) ? k : k-1;
        getDensityDiffusivity(i, j, kc, rhoDiffusivity_lo, densityDiffusivity_hi, cell_values, visc_turb, d_effective_diffusivity[prim_scalar_index],
                    d_turb_diff_comp_z[prim_scalar_index], const_diff_mode, turbulence_on);
        Real terrain_metric_lower = zero, terrain_metric_upper = zero;
        if (terrain_implicit) {
            const Real mol_diffusion_rate = d_effective_diffusivity[prim_scalar_index];
            TerrainMetricCellCoeffs(i, j, kc, domain_vert_lo, domain_k_hi, terrain_metric_lower, terrain_metric_upper,
                                      cell_values, visc_turb, mol_diffusion_rate, eddy_horiz_index,
                                      const_diff_mode, turbulence_on, z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y);
        }
        const Real rho_visc = (k <= khi) ? rhoDiffusivity_lo : densityDiffusivity_hi;
        const Real coef = rho_visc + ((k <= khi) ? terrain_metric_lower : terrain_metric_upper);
        const Real h_zeta = Compute_scale_zeta_AtKface(i, j, k, reciprocalSpacing, z_node_heights);
        const Real phi_hi = cell_values(i,j,k  ,n) / cell_values(i,j,k  ,ConsDensity_comp);
        const Real phi_lo = cell_values(i,j,k-1,n) / cell_values(i,j,k-1,ConsDensity_comp);
        const Real G = -implicit_fraction * coef * inv_stretched_dz / h_zeta * (phi_hi - phi_lo);
        zflux(i,j,k) = G / (mf_scale_x(i,j,0) * mf_scale_y(i,j,0));
    });
}
