#include <AMReX.H>
#include <AtmSim_Diffusion.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_Constants.H>
#include <AtmSim_GetRhoAlphaForFaces.H>

using namespace amrex;

void
ApplyMomentumDiffusion (const Box& bxx, const Box& bxy , const Box& bxz,
                    const Array4<Real>& x_momentum_tendency  ,
                    const Array4<Real>& y_momentum_tendency  ,
                    const Array4<Real>& z_momentum_tendency  ,
                    const Array4<const Real>& stress_xx,
                    const Array4<const Real>& stress_yy,
                    const Array4<const Real>& stress_zz,
                    const Array4<const Real>& shear_stress_12, const Array4<const Real>& stress_yx,
                    const Array4<const Real>& stress13_mf, const Array4<const Real>& stress_zx,
                    const Array4<const Real>& stress23_mf, const Array4<const Real>& stress_zy,
                    const Array4<const Real>& detJ ,
                    const Gpu::DeviceVector<Real>& stretch_dz_dev,
                    const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                    const Array4<const Real>& mf_scale_x,
                    const Array4<const Real>& mapfac_ux,
                    const Array4<const Real>& mf_v_xface,
                    const Array4<const Real>& mf_scale_y,
                    const Array4<const Real>& mf_u_yface,
                    const Array4<const Real>& mapfac_vy,
                    const bool stretched_grid_flag, const bool is_variable_dz)
{
    BL_PROFILE_VAR("ApplyMomentumDiffusion()",ApplyMomentumDiffusion);

    auto dxinv = dxInv[0], dyinv = dxInv[1], dzinv = dxInv[2];

    if (is_variable_dz) {
        ParallelFor(bxx, bxy, bxz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

            Real diffTendency  = ( (stress_xx(i  , j  , k  ) - stress_xx(i-1, j  ,k  )) * dxinv * map_area_factor
                                + (shear_stress_12(i  , j+1, k  ) - shear_stress_12(i  , j  ,k  )) * dyinv * map_area_factor
                                + (stress13_mf(i  , j  , k+1) - stress13_mf(i  , j  ,k  )) * dzinv );
            diffTendency      /= half_value*(detJ(i,j,k) + detJ(i-1,j,k));
            x_momentum_tendency(i,j,k) -= diffTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

            Real diffTendency  = ( (stress_yx(i+1, j  , k  ) - stress_yx(i  , j  , k  )) * dxinv * map_area_factor
                                + (stress_yy(i  , j  , k  ) - stress_yy(i  , j-1, k  )) * dyinv * map_area_factor
                                + (stress23_mf(i  , j  , k+1) - stress23_mf(i  , j  , k  )) * dzinv );
            diffTendency      /= half_value*(detJ(i,j,k) + detJ(i,j-1,k));
            y_momentum_tendency(i,j,k) -= diffTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            Real diffTendency  = ( (stress_zx(i+1, j  , k  ) - stress_zx(i  , j  , k  )) * dxinv * map_area_factor
                                + (stress_zy(i  , j+1, k  ) - stress_zy(i  , j  , k  )) * dyinv * map_area_factor
                                + (stress_zz(i  , j  , k  ) - stress_zz(i  , j  , k-1)) * dzinv );
            diffTendency      /= half_value*(detJ(i,j,k) + detJ(i,j,k-1));
            z_momentum_tendency(i,j,k) -= diffTendency;
        });

    } else if (stretched_grid_flag) {

        auto z_spacing_ptr = stretch_dz_dev.data();
        const int stretched_dz_count = static_cast<int>(stretch_dz_dev.size());

        ParallelFor(bxx, bxy, bxz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);
            const int kw = (k % stretched_dz_count + stretched_dz_count) % stretched_dz_count;

            Real diffTendency  = ( (stress_xx(i  , j  , k  ) - stress_xx(i-1, j  ,k  )) * dxinv * map_area_factor
                                + (shear_stress_12(i  , j+1, k  ) - shear_stress_12(i  , j  ,k  )) * dyinv * map_area_factor
                                + (stress13_mf(i  , j  , k+1) - stress13_mf(i  , j  ,k  )) / z_spacing_ptr[kw] );

            x_momentum_tendency(i,j,k) -= diffTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);
            const int kw = (k % stretched_dz_count + stretched_dz_count) % stretched_dz_count;

            Real diffTendency  = ( (stress_yx(i+1, j  , k  ) - stress_yx(i  , j  , k  )) * dxinv * map_area_factor
                                + (stress_yy(i  , j  , k  ) - stress_yy(i  , j-1, k  )) * dyinv * map_area_factor
                                + (stress23_mf(i  , j  , k+1) - stress23_mf(i  , j  , k  )) / z_spacing_ptr[kw] );

            y_momentum_tendency(i,j,k) -= diffTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            const int zbox_hi = (k % stretched_dz_count + stretched_dz_count) % stretched_dz_count;
            const int zbox_lo = ((k - 1) % stretched_dz_count + stretched_dz_count) % stretched_dz_count;
            Real local_inv_dz = two / (z_spacing_ptr[zbox_hi] + z_spacing_ptr[zbox_lo]);

            Real diffTendency  = ( (stress_zx(i+1, j  , k  ) - stress_zx(i  , j  , k  )) * dxinv * map_area_factor
                                + (stress_zy(i  , j+1, k  ) - stress_zy(i  , j  , k  )) * dyinv * map_area_factor
                                + (stress_zz(i  , j  , k  ) - stress_zz(i  , j  , k-1)) * local_inv_dz );

            z_momentum_tendency(i,j,k) -= diffTendency;
        });

    } else {

        ParallelFor(bxx, bxy, bxz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

            Real InvMapY_hi = one / mf_scale_y(i  ,j,0);
            Real InvMapY_lo = one / mf_scale_y(i-1,j,0);
            Real InvMapX_hi = one / (half_value * (mf_v_xface(i,j+1,0) + mf_v_xface(i-1,j+1,0)));
            Real InvMapX_lo = one / (half_value * (mf_v_xface(i,j  ,0) + mf_v_xface(i-1,j  ,0)));
            x_momentum_tendency(i,j,k) -= ( (stress_xx(i  , j  , k  )*InvMapY_hi - stress_xx(i-1, j  ,k  )*InvMapY_lo) * dxinv * map_area_factor
                                + (shear_stress_12(i  , j+1, k  )*InvMapX_hi - shear_stress_12(i  , j  ,k  )*InvMapX_lo) * dyinv * map_area_factor
                                + (stress13_mf(i  , j  , k+1)         - stress13_mf(i  , j  ,k  )        ) * dzinv );
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

            Real InvMapY_hi = one / (half_value * (mf_u_yface(i+1,j,0) + mf_u_yface(i+1,j-1,0)));
            Real InvMapY_lo = one / (half_value * (mf_u_yface(i  ,j,0) + mf_u_yface(i  ,j-1,0)));
            Real InvMapX_hi = one / mf_scale_x(i  ,j,0);
            Real InvMapX_lo = one / mf_scale_x(i,j-1,0);
            y_momentum_tendency(i,j,k) -= ( (shear_stress_12(i+1, j  , k  )*InvMapY_hi - shear_stress_12(i  , j  , k  )*InvMapY_lo) * dxinv * map_area_factor
                                + (stress_yy(i  , j  , k  )*InvMapX_hi - stress_yy(i  , j-1, k  )*InvMapX_lo) * dyinv * map_area_factor
                                + (stress23_mf(i  , j  , k+1)         - stress23_mf(i  , j  , k  )        ) * dzinv );
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            Real InvMapY_hi = one / mf_u_yface(i+1,j  ,0);
            Real InvMapY_lo = one / mf_u_yface(i  ,j  ,0);
            Real InvMapX_hi = one / mf_v_xface(i  ,j+1,0);
            Real InvMapX_lo = one / mf_v_xface(i  ,j  ,0);
            z_momentum_tendency(i,j,k) -= ( (stress13_mf(i+1, j  , k  )*InvMapY_hi - stress13_mf(i  , j  , k  )*InvMapY_lo) * dxinv * map_area_factor
                                + (stress23_mf(i  , j+1, k  )*InvMapX_hi - stress23_mf(i  , j  , k  )*InvMapX_lo) * dyinv * map_area_factor
                                + (stress_zz(i  , j  , k  )         - stress_zz(i  , j  , k-1)        ) * dzinv );
        });
    }
}

void
AddMomentumCountergradientTerm (const Box& bxx, const Box& bxy,
                          const Box& domain,
                          const int level,
                          const Array4<      Real>& x_momentum_tendency,
                          const Array4<      Real>& y_momentum_tendency,
                          const Array4<const Real>& cell_values,
                          const Array4<const Real>& visc_turb,
                          const Array4<const Real>& detJ,
                          const Gpu::DeviceVector<Real>& stretch_dz_dev,
                          const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                          const SolverSettings& solveConfig,
                          const bool stretched_grid_flag,
                          const bool is_variable_dz,
                          const Array4<const Real>& blocked_face_mask_xz,
                          const Array4<const Real>& blocked_face_mask_yz)
{
    BL_PROFILE_VAR("AddMomentumCountergradientTerm()",AddMomentumCountergradientTerm);

    const TurbulenceConfig& tc = solveConfig.turbSettings[level];
    if (!tc.uses_momentum_nonlocal_flux() || !visc_turb) {
        return;
    }

    const DiffusionSettings& dc = solveConfig.diffusionSettings;
    const bool const_diff_mode = (dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity);
    const bool turbulence_on  = tc.use_eddy_diffusivity;
    const Real visc_eff  = const_diff_mode ? dc.shear_viscosity / dc.transport_ref_density
                                 : dc.shear_viscosity;

    const int domain_vert_lo = domain.smallEnd(2);
    const int domain_k_hi = domain.bigEnd(2);
    const Real dzinv  = dxInv[2];
    const Real* z_spacing_ptr = stretched_grid_flag ? stretch_dz_dev.data() : nullptr;

    ParallelFor(bxx, bxy,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real rhoDiffusivity_lo = zero, densityDiffusivity_hi = zero;
        getDensityDiffusivityForFaces(i, j, k, 1, 0, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, visc_eff, const_diff_mode, turbulence_on);
        const Real avg_eddy_coef = half_value * (visc_turb(i, j, k, EddyCoeffIds::CountergradU_v) +
                                     visc_turb(i - 1, j, k, EddyCoeffIds::CountergradU_v));
        const bool face_open_lo = (k > domain_vert_lo) &&
            !(blocked_face_mask_xz && blocked_face_mask_xz.contains(i, j, k) && blocked_face_mask_xz(i, j, k) == zero);
        const bool face_open_hi = (k < domain_k_hi) &&
            !(blocked_face_mask_xz && blocked_face_mask_xz.contains(i, j, k + 1) && blocked_face_mask_xz(i, j, k + 1) == zero);
        const Real face_flux_lo = face_open_lo
            ? rhoDiffusivity_lo * half_value * (avg_eddy_coef + half_value * (visc_turb(i, j, k - 1, EddyCoeffIds::CountergradU_v) +
                                                        visc_turb(i - 1, j, k - 1, EddyCoeffIds::CountergradU_v)))
            : zero;
        const Real face_flux_hi = face_open_hi
            ? densityDiffusivity_hi * half_value * (avg_eddy_coef + half_value * (visc_turb(i, j, k + 1, EddyCoeffIds::CountergradU_v) +
                                                        visc_turb(i - 1, j, k + 1, EddyCoeffIds::CountergradU_v)))
            : zero;
        Real rhs_term = face_flux_hi - face_flux_lo;
        if (is_variable_dz) {
            rhs_term = rhs_term * dzinv / (half_value * (detJ(i, j, k) + detJ(i - 1, j, k)));
        } else if (stretched_grid_flag) {
            rhs_term /= z_spacing_ptr[k];
        } else {
            rhs_term *= dzinv;
        }
        x_momentum_tendency(i, j, k) -= rhs_term;
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real rhoDiffusivity_lo = zero, densityDiffusivity_hi = zero;
        getDensityDiffusivityForFaces(i, j, k, 0, 1, rhoDiffusivity_lo, densityDiffusivity_hi,
                            cell_values, visc_turb, visc_eff, const_diff_mode, turbulence_on);
        const Real avg_eddy_coef = half_value * (visc_turb(i, j, k, EddyCoeffIds::CountergradV_v) +
                                     visc_turb(i, j - 1, k, EddyCoeffIds::CountergradV_v));
        const bool face_open_lo = (k > domain_vert_lo) &&
            !(blocked_face_mask_yz && blocked_face_mask_yz.contains(i, j, k) && blocked_face_mask_yz(i, j, k) == zero);
        const bool face_open_hi = (k < domain_k_hi) &&
            !(blocked_face_mask_yz && blocked_face_mask_yz.contains(i, j, k + 1) && blocked_face_mask_yz(i, j, k + 1) == zero);
        const Real face_flux_lo = face_open_lo
            ? rhoDiffusivity_lo * half_value * (avg_eddy_coef + half_value * (visc_turb(i, j, k - 1, EddyCoeffIds::CountergradV_v) +
                                                        visc_turb(i, j - 1, k - 1, EddyCoeffIds::CountergradV_v)))
            : zero;
        const Real face_flux_hi = face_open_hi
            ? densityDiffusivity_hi * half_value * (avg_eddy_coef + half_value * (visc_turb(i, j, k + 1, EddyCoeffIds::CountergradV_v) +
                                                        visc_turb(i, j - 1, k + 1, EddyCoeffIds::CountergradV_v)))
            : zero;
        Real rhs_term = face_flux_hi - face_flux_lo;
        if (is_variable_dz) {
            rhs_term = rhs_term * dzinv / (half_value * (detJ(i, j, k) + detJ(i, j - 1, k)));
        } else if (stretched_grid_flag) {
            rhs_term /= z_spacing_ptr[k];
        } else {
            rhs_term *= dzinv;
        }
        y_momentum_tendency(i, j, k) -= rhs_term;
    });
}
