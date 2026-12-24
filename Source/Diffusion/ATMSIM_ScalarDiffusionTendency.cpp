#include "AtmSim_Diffusion.H"
#include "ATMSIM_ScalarDiffusion.H"
#include "AtmSim_NativeScalarDiffusion.H"
#include "AtmSim_EddyViscosity.H"
#include "ATMSIM_TerrainGeometry.H"

using namespace amrex;

void
ApplyScalarDiffusion_N (const Box& bx, const Box& domain,
                        int start_comp, int num_comp,
                        const Array4<const Real>& u,
                        const Array4<const Real>& v,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& cell_primitives,
                        const Array4<Real>& cell_tendency,
                        const Array4<Real>& xflux,
                        const Array4<Real>& yflux,
                        const Array4<Real>& zflux,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const Array4<const Real>& mf_scale_x,
                        const Array4<const Real>& mapfac_ux,
                        const Array4<const Real>& mf_v_xface,
                        const Array4<const Real>& mf_scale_y,
                        const Array4<const Real>& mf_u_yface,
                        const Array4<const Real>& mapfac_vy,
                              Array4<      Real>& heat_flux_x_arr,
                              Array4<      Real>& heat_flux_y_arr,
                              Array4<      Real>& heat_flux_z_arr,
                              Array4<      Real>& moisture_flux1_x,
                              Array4<      Real>& moisture_flux1_y,
                              Array4<      Real>& moisture_flux1_z,
                              Array4<      Real>& moisture_flux2_z,
                        const Array4<const Real>& visc_turb,
                        const SolverSettings &solveConfig,
                        const int level,
                        const BCRec* edge_rec_ptr,
                        const bool use_SurfaceModel,
                        const Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                        const Real implicit_fraction,
                        const ScalarDiffusionRefluxArrays* reflux_flux_views,
                        const Array4<const Real>& blocked_face_mask_zz,
                        const Array4<const Real>& wall_hflux_ext,
                        const Array4<const Real>& wall_qflux_ext)
{
    BL_PROFILE_VAR("ApplyScalarDiffusion_N()",ApplyScalarDiffusion_N);

    const Real explicit_weight = one - implicit_fraction;

#include "ATMSIM_SetupScalarDiffusion.H"

    for (int n(0); n<num_comp; ++n) {
        const int quantity_index = start_comp + n;
        const ScalarDiffPolicy quantity_diff_policy =
            ResolveQuantityDiffusionPolicy(quantity_index, diffusionSettings);

        ScalarDiffusionStateViews field;
        field.scalar = cell_primitives;
        field.advected_comp = quantity_diff_policy.advected_comp;
        field.density = cell_values;
        field.density_comp = ConsDensity_comp;
        field.visc_turb = visc_turb;
        field.xflux = xflux;
        field.yflux = yflux;
        field.zflux = zflux;
        field.flux_evaluator = quantity_diff_policy.flux_evaluator;
        field.rhs = cell_tendency;
        field.rhs_comp = quantity_diff_policy.rhs_comp;

        ScalarDiffusionFluxOptions scalar_flux_policy;
        scalar_flux_policy.coefficients = quantity_diff_policy.coefficients;
        scalar_flux_policy.coefficient_switches = {const_diff_mode, turbulence_on};
        scalar_flux_policy.surface = {
            SurfaceLayer_xlo, SurfaceLayer_xhi, SurfaceLayer_ylo, SurfaceLayer_yhi,
            SurfaceLayer_zlo, SurfaceLayer_zhi
        };
        if (quantity_diff_policy.is_pot_temp) {
            scalar_flux_policy.prescribed.fixed_x_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_y_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_z_on_lateral = true;
            scalar_flux_policy.prescribed.x = Array4<const Real>(heat_flux_x_arr);
            scalar_flux_policy.prescribed.y = Array4<const Real>(heat_flux_y_arr);
            scalar_flux_policy.prescribed.z = Array4<const Real>(heat_flux_z_arr);
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.z = heat_flux_z_arr;
        } else if (quantity_diff_policy.is_first_moist_comp) {
            scalar_flux_policy.prescribed.fixed_x_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_y_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_z_on_lateral = true;
            scalar_flux_policy.prescribed.x = Array4<const Real>(moisture_flux1_x);
            scalar_flux_policy.prescribed.y = Array4<const Real>(moisture_flux1_y);
            scalar_flux_policy.prescribed.z = Array4<const Real>(moisture_flux1_z);
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.z = moisture_flux1_z;
        } else if (quantity_diff_policy.is_second_moist_comp) {
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.record_on_surface = true;
            scalar_flux_policy.diagnostic.z = moisture_flux2_z;
        }

        ComputeScalarFaceFluxes_N(
            bx, domain, field, scalar_flux_policy, reciprocalSpacing, u, v, mapfac_ux, mf_u_yface,
            mf_v_xface, mapfac_vy, edge_rec_ptr, quantity_diff_policy.edge_comp);
        if (quantity_diff_policy.rescale_vert_flux) {
            RescaleScalarVerticalFlux(
                zbx, zflux, field.flux_evaluator, explicit_weight);
        }
        if (blocked_face_mask_zz) {
            const int fc = field.flux_evaluator;
            const Box mbx = zbx & amrex::convert(Box(blocked_face_mask_zz), zbx.ixType());
            ParallelFor(mbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                zflux(i,j,k,fc) *= blocked_face_mask_zz(i,j,k);
            });
            if ((quantity_diff_policy.is_first_moist_comp && moisture_flux1_z) || (quantity_diff_policy.is_second_moist_comp && moisture_flux2_z)) {
                const Array4<Real>& moisture_flux_z = quantity_diff_policy.is_first_moist_comp ? moisture_flux1_z : moisture_flux2_z;
                const Array4<const Real> wall_moisture_flux_arr = quantity_diff_policy.is_first_moist_comp ? wall_qflux_ext : Array4<const Real>{};
                const Box qbx = mbx & amrex::convert(Box(moisture_flux_z), zbx.ixType());
                ParallelFor(qbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const Real wall_moisture_flux = (wall_moisture_flux_arr && wall_moisture_flux_arr.contains(i,j,k))
                                      ? cell_values(i,j,k,ConsDensity_comp) * wall_moisture_flux_arr(i,j,k) : zero;
                    moisture_flux_z(i,j,k) = (blocked_face_mask_zz(i,j,k) == zero) ? wall_moisture_flux : blocked_face_mask_zz(i,j,k) * moisture_flux_z(i,j,k);
                });
            }
            if (quantity_index == RhoPotTemp_comp && heat_flux_z_arr) {
                const Box hbx = mbx & amrex::convert(Box(heat_flux_z_arr), zbx.ixType());
                ParallelFor(hbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const Real wall_flux_val = (wall_hflux_ext && wall_hflux_ext.contains(i,j,k))
                                      ? cell_values(i,j,k,ConsDensity_comp) * wall_hflux_ext(i,j,k) : zero;
                    heat_flux_z_arr(i,j,k) = (blocked_face_mask_zz(i,j,k) == zero) ? wall_flux_val : blocked_face_mask_zz(i,j,k) * heat_flux_z_arr(i,j,k);
                });
            }
        }
        const bool use_nonlocal =
            (quantity_diff_policy.is_pot_temp && turbSettings.uses_theta_nonlocal_flux()) ||
            (quantity_diff_policy.is_first_moist_comp && turbSettings.uses_moisture_nonlocal_flux());
        if (use_nonlocal) {
            const int nonlocal_comp = quantity_diff_policy.is_pot_temp ? EddyCoeffIds::CountergradPotTemp_v : EddyCoeffIds::CountergradMoist_v;
            AddScalarNonlocalVerticalFlux(
                zbx, domain, field, scalar_flux_policy, nonlocal_comp, blocked_face_mask_zz);
        }
        AccumulateScalarDiffusionRhs_N(
            bx, xflux, yflux, zflux, field.flux_evaluator, cell_tendency, field.rhs_comp,
            reciprocalSpacing, mf_scale_x, mf_scale_y);
        if (reflux_flux_views) {
            AddScalarDiffusionCoarseFineFluxes_N(
                bx, xflux, yflux, zflux, field.flux_evaluator, *reflux_flux_views, field.rhs_comp, mf_scale_x, mf_scale_y);
        }
    }
}

void
ApplyScalarDiffusion_S (const Box& bx, const Box& domain,
                        int start_comp, int num_comp,
                        const Array4<const Real>& u,
                        const Array4<const Real>& v,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& cell_primitives,
                        const Array4<Real>& cell_tendency,
                        const Array4<Real>& xflux,
                        const Array4<Real>& yflux,
                        const Array4<Real>& zflux,
                        const Gpu::DeviceVector<Real>& stretch_dz_dev,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const Array4<const Real>& mf_scale_x,
                        const Array4<const Real>& mapfac_ux,
                        const Array4<const Real>& mf_v_xface,
                        const Array4<const Real>& mf_scale_y,
                        const Array4<const Real>& mf_u_yface,
                        const Array4<const Real>& mapfac_vy,
                              Array4<      Real>& heat_flux_x_arr,
                              Array4<      Real>& heat_flux_y_arr,
                              Array4<      Real>& heat_flux_z_arr,
                              Array4<      Real>& moisture_flux1_x,
                              Array4<      Real>& moisture_flux1_y,
                              Array4<      Real>& moisture_flux1_z,
                              Array4<      Real>& moisture_flux2_z,
                        const Array4<const Real>& visc_turb,
                        const SolverSettings &solveConfig,
                        const int level,
                        const BCRec* edge_rec_ptr,
                        const bool use_SurfaceModel,
                        const Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                        const Real implicit_fraction,
                        const ScalarDiffusionRefluxArrays* reflux_flux_views)
{
    BL_PROFILE_VAR("ApplyScalarDiffusion_S()",ApplyScalarDiffusion_S);

    const Real explicit_weight = one - implicit_fraction;

#include "ATMSIM_SetupScalarDiffusion.H"

    int klo = domain.smallEnd(2);
    int khi = domain.bigEnd(2);
    auto z_spacing_ptr = stretch_dz_dev.data();

    for (int n(0); n<num_comp; ++n) {
        const int quantity_index = start_comp + n;
        const ScalarDiffPolicy quantity_diff_policy =
            ResolveQuantityDiffusionPolicy(quantity_index, diffusionSettings);

        ScalarDiffusionStateViews field;
        field.scalar = cell_primitives;
        field.advected_comp = quantity_diff_policy.advected_comp;
        field.density = cell_values;
        field.density_comp = ConsDensity_comp;
        field.visc_turb = visc_turb;
        field.xflux = xflux;
        field.yflux = yflux;
        field.zflux = zflux;
        field.flux_evaluator = quantity_diff_policy.flux_evaluator;
        field.rhs = cell_tendency;
        field.rhs_comp = quantity_diff_policy.rhs_comp;

        ScalarDiffusionFluxOptions scalar_flux_policy;
        scalar_flux_policy.coefficients = quantity_diff_policy.coefficients;
        scalar_flux_policy.coefficient_switches = {const_diff_mode, turbulence_on};
        scalar_flux_policy.surface = {
            SurfaceLayer_xlo, SurfaceLayer_xhi, SurfaceLayer_ylo, SurfaceLayer_yhi,
            SurfaceLayer_zlo, SurfaceLayer_zhi
        };
        if (quantity_diff_policy.is_pot_temp) {
            scalar_flux_policy.prescribed.fixed_x_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_y_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_z_on_lateral = true;
            scalar_flux_policy.prescribed.x = Array4<const Real>(heat_flux_x_arr);
            scalar_flux_policy.prescribed.y = Array4<const Real>(heat_flux_y_arr);
            scalar_flux_policy.prescribed.z = Array4<const Real>(heat_flux_z_arr);
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.z = heat_flux_z_arr;
        } else if (quantity_diff_policy.is_first_moist_comp) {
            scalar_flux_policy.prescribed.fixed_x_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_y_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_z_on_lateral = true;
            scalar_flux_policy.prescribed.x = Array4<const Real>(moisture_flux1_x);
            scalar_flux_policy.prescribed.y = Array4<const Real>(moisture_flux1_y);
            scalar_flux_policy.prescribed.z = Array4<const Real>(moisture_flux1_z);
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.z = moisture_flux1_z;
        } else if (quantity_diff_policy.is_second_moist_comp) {
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.record_on_surface = true;
            scalar_flux_policy.diagnostic.z = moisture_flux2_z;
        }

        const Real inv_cell_size = reciprocalSpacing[0];
        const Real inv_spacing_y = reciprocalSpacing[1];
        ComputeScalarFaceFluxes_S(
            bx, domain, field, scalar_flux_policy, inv_cell_size, inv_spacing_y, z_spacing_ptr, klo, khi,
            u, v, mapfac_ux, mf_u_yface, mf_v_xface, mapfac_vy, edge_rec_ptr, quantity_diff_policy.edge_comp);
        if (quantity_diff_policy.rescale_vert_flux) {
            RescaleScalarVerticalFlux(
                zbx, zflux, field.flux_evaluator, explicit_weight);
        }
        const bool use_nonlocal =
            (quantity_diff_policy.is_pot_temp && turbSettings.uses_theta_nonlocal_flux()) ||
            (quantity_diff_policy.is_first_moist_comp && turbSettings.uses_moisture_nonlocal_flux());
        if (use_nonlocal) {
            const int nonlocal_comp = (!(quantity_diff_policy.is_pot_temp) ? (EddyCoeffIds::CountergradMoist_v) : (EddyCoeffIds::CountergradPotTemp_v));
            AddScalarNonlocalVerticalFlux(
                zbx, domain, field, scalar_flux_policy, nonlocal_comp);
        }
        AccumulateScalarDiffusionRhs_S(
            bx, xflux, yflux, zflux, field.flux_evaluator, cell_tendency, field.rhs_comp,
            mf_scale_x, mf_scale_y, inv_cell_size, inv_spacing_y, z_spacing_ptr);
        if (reflux_flux_views) {
            AddScalarDiffusionCoarseFineFluxes_S(
                bx, xflux, yflux, zflux, field.flux_evaluator, *reflux_flux_views, field.rhs_comp, mf_scale_x, mf_scale_y,
                z_spacing_ptr, reciprocalSpacing[2]);
        }
    }
}

void
ApplyScalarDiffusion_T (const Box& bx, const Box& domain,
                        int start_comp, int num_comp,
                        const bool& rotate,
                        const Array4<const Real>& u,
                        const Array4<const Real>& v,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& cell_primitives,
                        const Array4<Real>& cell_tendency,
                        const Array4<Real>& xflux,
                        const Array4<Real>& yflux,
                        const Array4<Real>& zflux,
                        const Array4<const Real>& z_node_heights,
                        const Array4<const Real>& z_cc_field,
                        const Array4<const Real>& ax,
                        const Array4<const Real>& ay,
                        const Array4<const Real>&  ,
                        const Array4<const Real>& detJ,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        const Array4<const Real>& mf_scale_x,
                        const Array4<const Real>& mapfac_ux,
                        const Array4<const Real>& mf_v_xface,
                        const Array4<const Real>& mf_scale_y,
                        const Array4<const Real>& mf_u_yface,
                        const Array4<const Real>& mapfac_vy,
                              Array4<      Real>& heat_flux_x_arr,
                              Array4<      Real>& heat_flux_y_arr,
                              Array4<      Real>& heat_flux_z_arr,
                              Array4<      Real>& moisture_flux1_x,
                              Array4<      Real>& moisture_flux1_y,
                              Array4<      Real>& moisture_flux1_z,
                              Array4<      Real>& moisture_flux2_z,
                        const Array4<const Real>& visc_turb,
                        const SolverSettings &solveConfig,
                        const int level,
                        const BCRec* edge_rec_ptr,
                        const BCRec* bc_host_ptr,
                        const bool use_SurfaceModel,
                        const Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                        const Real implicit_fraction,
                        const ScalarDiffusionRefluxArrays* reflux_flux_views)
{
    BL_PROFILE_VAR("ApplyScalarDiffusion_T()",ApplyScalarDiffusion_T);

    const Real explicit_weight = one - implicit_fraction;

#include "ATMSIM_SetupScalarDiffusion.H"

    for (int n(0); n<num_comp; ++n) {
        const int quantity_index = start_comp + n;
        const ScalarDiffPolicy quantity_diff_policy =
            ResolveQuantityDiffusionPolicy(quantity_index, diffusionSettings);

        ScalarDiffusionStateViews field;
        field.scalar = cell_primitives;
        field.advected_comp = quantity_diff_policy.advected_comp;
        field.density = cell_values;
        field.density_comp = ConsDensity_comp;
        field.visc_turb = visc_turb;
        field.xflux = xflux;
        field.yflux = yflux;
        field.zflux = zflux;
        field.flux_evaluator = quantity_diff_policy.flux_evaluator;
        field.rhs = cell_tendency;
        field.rhs_comp = quantity_diff_policy.rhs_comp;

        ScalarDiffusionFluxOptions scalar_flux_policy;
        scalar_flux_policy.coefficients = quantity_diff_policy.coefficients;
        scalar_flux_policy.coefficient_switches = {const_diff_mode, turbulence_on};
        scalar_flux_policy.surface = {
            SurfaceLayer_xlo, SurfaceLayer_xhi, SurfaceLayer_ylo, SurfaceLayer_yhi,
            SurfaceLayer_zlo, SurfaceLayer_zhi
        };
        if (quantity_diff_policy.is_pot_temp) {
            scalar_flux_policy.prescribed.fixed_x_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_y_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_z_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_x_on_zlo = SurfaceLayer_zlo && rotate;
            scalar_flux_policy.prescribed.fixed_y_on_zlo = SurfaceLayer_zlo && rotate;
            scalar_flux_policy.prescribed.x = Array4<const Real>(heat_flux_x_arr);
            scalar_flux_policy.prescribed.y = Array4<const Real>(heat_flux_y_arr);
            scalar_flux_policy.prescribed.z = Array4<const Real>(heat_flux_z_arr);
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.z = heat_flux_z_arr;
        } else if (quantity_diff_policy.is_first_moist_comp) {
            scalar_flux_policy.prescribed.fixed_x_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_y_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_z_on_lateral = true;
            scalar_flux_policy.prescribed.fixed_x_on_zlo = SurfaceLayer_zlo && rotate;
            scalar_flux_policy.prescribed.fixed_y_on_zlo = SurfaceLayer_zlo && rotate;
            scalar_flux_policy.prescribed.x = Array4<const Real>(moisture_flux1_x);
            scalar_flux_policy.prescribed.y = Array4<const Real>(moisture_flux1_y);
            scalar_flux_policy.prescribed.z = Array4<const Real>(moisture_flux1_z);
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.z = moisture_flux1_z;
        } else if (quantity_diff_policy.is_second_moist_comp) {
            scalar_flux_policy.diagnostic.enabled = true;
            scalar_flux_policy.diagnostic.record_on_surface = true;
            scalar_flux_policy.diagnostic.z = moisture_flux2_z;
        }

        ComputeScalarFaceFluxes_T(
            bx, domain, field, scalar_flux_policy, rotate, z_node_heights, z_cc_field, reciprocalSpacing,
            u, v, mapfac_ux, mapfac_vy, edge_rec_ptr, quantity_diff_policy.edge_comp);
        if (quantity_diff_policy.rescale_vert_flux) {
            RescaleScalarVerticalFlux(
                zbx, zflux, field.flux_evaluator, explicit_weight);
        }
        if (quantity_diff_policy.rescale_vert_flux && solveConfig.implicit_terrain_coupling &&
            implicit_fraction > zero) {
            RemoveImplicitTerrainMetric_T(
                bx, domain, field, scalar_flux_policy, z_node_heights, reciprocalSpacing, mf_scale_x, mf_scale_y, implicit_fraction);
        }
        const bool use_nonlocal =
            (quantity_diff_policy.is_pot_temp && turbSettings.uses_theta_nonlocal_flux()) ||
            (quantity_diff_policy.is_first_moist_comp && turbSettings.uses_moisture_nonlocal_flux());
        if (use_nonlocal) {
            const int nonlocal_comp = quantity_diff_policy.is_pot_temp ? EddyCoeffIds::CountergradPotTemp_v : EddyCoeffIds::CountergradMoist_v;
            AddScalarNonlocalVerticalFlux(
                zbx, domain, field, scalar_flux_policy, nonlocal_comp);
        }

        const bool skip_lower_z_flux = (!(SurfaceLayer_zlo) ? ((bc_host_ptr[quantity_diff_policy.edge_comp].lo(2) == AtmSimBCType::foextrap)) : (!(quantity_diff_policy.is_pot_temp || quantity_diff_policy.is_first_moist_comp)));
        const bool skip_upper_z_flux =
            !SurfaceLayer_zhi && (bc_host_ptr[quantity_diff_policy.edge_comp].hi(2) == AtmSimBCType::foextrap);
        AccumulateScalarDiffusionMappedRhs_T(
            bx, domain, field, z_node_heights, ax, ay, detJ, reciprocalSpacing, mf_scale_x, mf_u_yface,
            mf_scale_y, mf_v_xface, skip_lower_z_flux, skip_upper_z_flux);
        if (reflux_flux_views) {
            AddScalarDiffusionCoarseFineFluxes_T(
                bx, domain, xflux, yflux, zflux, field.flux_evaluator, *reflux_flux_views, field.rhs_comp,
                z_node_heights, ax, ay, reciprocalSpacing, mf_scale_x, mf_scale_y, mf_u_yface, mf_v_xface,
                skip_lower_z_flux, skip_upper_z_flux);
        }
    }
}
