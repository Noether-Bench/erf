#include "AtmSim_Diffusion.H"
#include "AtmSim_EddyViscosity.H"
#include <AtmSim_EmbBoundStruct.H>
#include "AtmSim_NativeScalarDiffusion.H"
#include <AMReX.H>
#include <AMReX_EB_Slopes_K.H>
#include <ATMSIM_EMBBOUND.H>
#include <AtmSim_Diffusion.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_EmbBoundSlopes.H>
#include <AtmSim_DiffStruct.H>

using namespace amrex;

void
ApplyScalarDiffusion_EB (const Box& bx, const Box& domain,
                        int start_comp, int num_comp,
                        const Array4<const Real>& u,
                        const Array4<const Real>& v,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& cell_primitives,
                        const Array4<Real>& cell_tendency,
                        const Array4<Real>& xflux,
                        const Array4<Real>& yflux,
                        const Array4<Real>& zflux,
                        const Array4<const EBCellFlag>& cell_flags_arr,
                        const Array4<const Real>& x_metric_arr,
                        const Array4<const Real>& y_metric_arr,
                        const Array4<const Real>& z_metric_arr,
                        const Array4<const Real>& detJ,
                        [[maybe_unused]] const Array4<const Real>& eb_boundary_area_arr,
                        [[maybe_unused]] const Array4<const Real>& bcent_arr,
                        const Real* dx_arr,
                        const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                        [[maybe_unused]] Array4<Real>& heat_flux_z_arr,
                        [[maybe_unused]] Array4<Real>& moisture_flux1_z,
                        [[maybe_unused]] Array4<Real>& moisture_flux2_z,
                        Array4<Real>& eb_heat_flux,
                        const Array4<const Real>& visc_turb,
                        const SolverSettings &solveConfig,
                        const int level,
                        const BCRec* edge_rec_ptr,
                        const bool use_SurfaceModel,
                        const Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers)
{
    BL_PROFILE_VAR("ApplyScalarDiffusion_EB()",ApplyScalarDiffusion_EB);

#include "ATMSIM_SetupDiff.H"

    EBSettings ebSettings = solveConfig.ebSettings;
    const bool l_similarity_wall = (ebSettings.eb_wall_condition == EBWallCondition::SurfaceBoundary);

    const Real inv_stretched_dz = reciprocalSpacing[2];
    const Real dx = dx_arr[0];
    const Real dy = dx_arr[1];
    const Real dz = dx_arr[2];
    const Real vol = dx * dy * dz;

    for (int n(0); n<num_comp; ++n) {
        const int quantity_index = start_comp + n;
        const int prim_var_index = quantity_index - 1;
        const int prim_scalar_index = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ? PrimTracer_comp : prim_var_index;
        int edge_comp = (quantity_index >= RhoTracer_comp && quantity_index < RhoTracer_comp+NTRACERS) ?
                       BoundaryFieldIds::RhoTracer_bc_comp : quantity_index;
        if (edge_comp > BoundaryFieldIds::RhoTracer_bc_comp) edge_comp -= (NTRACERS-1);
        const Real mol_diffusion_rate = prim_mol_diff[prim_scalar_index];
        const int  turb_x_comp    = turb_diff_comp_x[prim_scalar_index];
        const int  turb_y_comp    = turb_diff_comp_y[prim_scalar_index];
        const int  turb_z_comp    = turb_diff_comp_z[prim_scalar_index];

        ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real faceDensity  = const_diff_mode ? half_value * ( cell_values(i, j, k, ConsDensity_comp) + cell_values(i-1, j, k, ConsDensity_comp) ) : one;
            Real rho_visc = faceDensity * mol_diffusion_rate;
            if (turbulence_on) {
                rho_visc += half_value * ( visc_turb(i  , j, k, turb_x_comp)
                                     + visc_turb(i-1, j, k, turb_x_comp) );
            }

            bool dirichlet_on_xlo = ( (i == dom_lo.x) &&
                                   ( (edge_rec_ptr[edge_comp].lo(0) == AtmSimBCType::ext_dir)      ||
                                     (edge_rec_ptr[edge_comp].lo(0) == AtmSimBCType::ext_dir_primitive) ||
                                     (edge_rec_ptr[edge_comp].lo(0) == AtmSimBCType::ext_dir_flow_aware && u(dom_lo.x,j,k) >= zero) ) );

            bool dirichlet_on_xhi = ( (i == dom_hi.x+1) &&
                                   ( (edge_rec_ptr[edge_comp].hi(0) == AtmSimBCType::ext_dir)      ||
                                     (edge_rec_ptr[edge_comp].hi(0) == AtmSimBCType::ext_dir_primitive) ||
                                     (edge_rec_ptr[edge_comp].hi(0) == AtmSimBCType::ext_dir_flow_aware && u(dom_hi.x+1,j,k) <= zero) ) );

            if (dirichlet_on_xlo) {
                xflux(i,j,k) = -rho_visc * ( -(Real(8.)/three) * cell_primitives(i-1, j, k, prim_var_index)
                                                 + three * cell_primitives(i  , j, k, prim_var_index)
                                            - (one/three) * cell_primitives(i+1, j, k, prim_var_index) ) * inv_cell_size;
            } else if (dirichlet_on_xhi) {
                xflux(i,j,k) = -rho_visc * (  (Real(8.)/three) * cell_primitives(i  , j, k, prim_var_index)
                                                 - three * cell_primitives(i-1, j, k, prim_var_index)
                                            + (one/three) * cell_primitives(i-2, j, k, prim_var_index) ) * inv_cell_size;
            } else {
                if (cell_flags_arr(i,j,k).isCovered()) {
                    xflux(i,j,k) = -rho_visc * ( cell_primitives(i-3, j, k, prim_var_index)
                                            - three*cell_primitives(i-2, j, k, prim_var_index)
                                            + two*cell_primitives(i-1, j, k, prim_var_index) ) * inv_cell_size;
                } else if (cell_flags_arr(i-1,j,k).isCovered()) {
                    xflux(i,j,k) = -rho_visc * ( three*cell_primitives(i+1, j, k, prim_var_index)
                                            -    cell_primitives(i+2, j, k, prim_var_index)
                                            - two*cell_primitives(i, j, k, prim_var_index) ) * inv_cell_size;
                } else {
                    xflux(i,j,k) = -rho_visc * ( cell_primitives(i  , j, k, prim_var_index)
                                               - cell_primitives(i-1, j, k, prim_var_index) ) * inv_cell_size;
                }
            }
        });
        ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real faceDensity  = const_diff_mode ? half_value * ( cell_values(i, j, k, ConsDensity_comp) + cell_values(i, j-1, k, ConsDensity_comp) ) : one;
            Real rho_visc = faceDensity * mol_diffusion_rate;
            if (turbulence_on) {
                rho_visc += half_value * ( visc_turb(i, j  , k, turb_y_comp)
                                     + visc_turb(i, j-1, k, turb_y_comp) );
            }

            bool dirichlet_on_ylo = ( (j == dom_lo.y) &&
                                   ( (edge_rec_ptr[edge_comp].lo(1) == AtmSimBCType::ext_dir)      ||
                                     (edge_rec_ptr[edge_comp].lo(1) == AtmSimBCType::ext_dir_primitive) ||
                                     (edge_rec_ptr[edge_comp].lo(1) == AtmSimBCType::ext_dir_flow_aware && v(i,dom_lo.y,k) >= zero) ) );

            bool dirichlet_on_yhi = ( (j == dom_hi.y+1) &&
                                   ( (edge_rec_ptr[edge_comp].hi(1) == AtmSimBCType::ext_dir)      ||
                                     (edge_rec_ptr[edge_comp].hi(1) == AtmSimBCType::ext_dir_primitive) ||
                                     (edge_rec_ptr[edge_comp].hi(1) == AtmSimBCType::ext_dir_flow_aware && v(i,dom_hi.y+1,k) <= zero) ) );

            if (dirichlet_on_ylo) {
                yflux(i,j,k) = -rho_visc * ( -(Real(8.)/three) * cell_primitives(i, j-1, k, prim_var_index)
                                                 + three * cell_primitives(i, j  , k, prim_var_index)
                                            - (one/three) * cell_primitives(i, j+1, k, prim_var_index) ) * inv_spacing_y;
            } else if (dirichlet_on_yhi) {
                yflux(i,j,k) = -rho_visc * (  (Real(8.)/three) * cell_primitives(i, j  , k, prim_var_index)
                                                 - three * cell_primitives(i, j-1, k, prim_var_index)
                                            + (one/three) * cell_primitives(i, j-2, k, prim_var_index) ) * inv_spacing_y;
            } else {
                if (cell_flags_arr(i,j,k).isCovered()) {
                    yflux(i,j,k) = -rho_visc * ( cell_primitives(i, j-3, k, prim_var_index)
                                            - three*cell_primitives(i, j-2, k, prim_var_index)
                                            + two*cell_primitives(i, j-1, k, prim_var_index) ) * inv_spacing_y;
                } else if (cell_flags_arr(i,j-1,k).isCovered()) {
                    yflux(i,j,k) = -rho_visc * ( three*cell_primitives(i, j+1, k, prim_var_index)
                                            -    cell_primitives(i, j+2, k, prim_var_index)
                                            - two*cell_primitives(i, j, k, prim_var_index) ) * inv_spacing_y;
                } else {
                    yflux(i,j,k) = -rho_visc * (cell_primitives(i, j, k, prim_var_index)
                                               - cell_primitives(i, j-1, k, prim_var_index)) * inv_spacing_y;
                }
            }
        });
        ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real faceDensity  = const_diff_mode ? half_value * ( cell_values(i, j, k, ConsDensity_comp) + cell_values(i, j, k-1, ConsDensity_comp) ) : one;
            Real rho_visc = faceDensity * mol_diffusion_rate;
            if (turbulence_on) {
                rho_visc += half_value * ( visc_turb(i, j, k  , turb_z_comp)
                                     + visc_turb(i, j, k-1, turb_z_comp) );
            }

            bool dirichlet_on_zlo = ( ((edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir) ||
                                     (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive))
                                    && k == dom_lo.z);
            bool dirichlet_on_zhi = ( ((edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir) ||
                                     (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive))
                                    && k == dom_hi.z+1);
            bool Similarity_on_zlo = ( use_SurfaceModel && k == dom_lo.z);

            if (dirichlet_on_zlo) {
                zflux(i,j,k) = -rho_visc * ( -(Real(8.)/three) * cell_primitives(i, j, k-1, prim_var_index)
                                                 + three * cell_primitives(i, j, k  , prim_var_index)
                                            - (one/three) * cell_primitives(i, j, k+1, prim_var_index) ) * inv_stretched_dz;
            } else if (dirichlet_on_zhi) {
                zflux(i,j,k) = -rho_visc * (  (Real(8.)/three) * cell_primitives(i, j, k  , prim_var_index)
                                                 - three * cell_primitives(i, j, k-1, prim_var_index)
                                            + (one/three) * cell_primitives(i, j, k-2, prim_var_index) ) * inv_stretched_dz;
            } else if (Similarity_on_zlo && (quantity_index == RhoPotTemp_comp)) {
                zflux(i,j,k) = heat_flux_z_arr(i,j,0);
            } else if (Similarity_on_zlo && (quantity_index == RhoMoist1_comp)) {
                zflux(i,j,k) = moisture_flux1_z(i,j,0);
            } else {
                if (cell_flags_arr(i,j,k).isCovered()) {
                    zflux(i,j,k) = -rho_visc * ( cell_primitives(i, j, k-3, prim_var_index)
                                            - three*cell_primitives(i, j, k-2, prim_var_index)
                                            + two*cell_primitives(i, j, k-1, prim_var_index) ) * inv_stretched_dz;
                } else if (cell_flags_arr(i,j,k-1).isCovered()) {
                    zflux(i,j,k) = -rho_visc * ( three*cell_primitives(i, j, k+1, prim_var_index)
                                            -    cell_primitives(i, j, k+2, prim_var_index)
                                            - two*cell_primitives(i, j, k, prim_var_index) ) * inv_stretched_dz;
                } else {
                    zflux(i,j,k) = -rho_visc * (cell_primitives(i, j, k, prim_var_index)
                                              - cell_primitives(i, j, k-1, prim_var_index)) * inv_stretched_dz;
                }
            }

        });

        ParallelFor(bx,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (!cell_flags_arr(i,j,k).isCovered()) {
                cell_tendency(i,j,k,quantity_index) -= ((x_metric_arr(i+1,j,k) * xflux(i+1,j  ,k  ) - x_metric_arr(i,j,k) * xflux(i, j, k)) * inv_cell_size
                                            +(y_metric_arr(i,j+1,k) * yflux(i  ,j+1,k  ) - y_metric_arr(i,j,k) * yflux(i, j, k)) * inv_spacing_y
                                            +(z_metric_arr(i,j,k+1) * zflux(i  ,j  ,k+1) - z_metric_arr(i,j,k) * zflux(i, j, k)) * inv_stretched_dz)
                                            / detJ(i,j,k);
            }
        });

        const bool l_density_theta = (quantity_index == RhoPotTemp_comp);
        if (l_similarity_wall && l_density_theta) {
            ParallelFor(bx,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (cell_flags_arr(i,j,k).isSingleValued()) {

                    Real axm = x_metric_arr(i  ,j  ,k  );
                    Real axp = x_metric_arr(i+1,j  ,k  );
                    Real aym = y_metric_arr(i  ,j  ,k  );
                    Real ayp = y_metric_arr(i  ,j+1,k  );
                    Real azm = z_metric_arr(i  ,j  ,k  );
                    Real azp = z_metric_arr(i  ,j  ,k+1);

                    Real adx = (axm-axp) * dy * dz;
                    Real ady = (aym-ayp) * dx * dz;
                    Real adz = (azm-azp) * dx * dy;

                    Real barea = std::sqrt(adx*adx + ady*ady + adz*adz);

                    cell_tendency(i,j,k,quantity_index) += barea * eb_heat_flux(i,j,k) / (vol * detJ(i,j,k));
                }
            });
        }

    }
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void make_tangent_basis (Real nx, Real ny, Real nz,
                               Real& tangent1_x, Real& tangent1_y, Real& tangent1_z,
                               Real& tangent2_x, Real& tangent2_y, Real& tangent2_z)
{
    constexpr Real tol = Real(1.e4)*machine_epsilon;

    Real tangent1_norm2 = ny*ny + nz*nz;
    if (tangent1_norm2 > tol) {
        Real tangent1_norm_inv = one / std::sqrt(tangent1_norm2);
        tangent1_x = ( one - nx * nx) * tangent1_norm_inv;
        tangent1_y = (     - nx * ny) * tangent1_norm_inv;
        tangent1_z = (     - nx * nz) * tangent1_norm_inv;
    } else {
        tangent1_x = zero;
        tangent1_y = zero;
        tangent1_z = zero;
    }

    Real tangent2_norm2 = nx*nx + nz*nz;
    if (tangent2_norm2 > tol) {
        Real tangent2_norm_inv = one / std::sqrt(tangent2_norm2);
        tangent2_x = (     - ny * nx) * tangent2_norm_inv;
        tangent2_y = ( one - ny * ny) * tangent2_norm_inv;
        tangent2_z = (     - ny * nz) * tangent2_norm_inv;
    } else {
        tangent2_x = zero;
        tangent2_y = zero;
        tangent2_z = zero;
    }
}

namespace atmsim_detail_DiffusionSrcForMom_EB {

template <int MomentumDir, EBWallCondition WallKind>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real eb_wall_adjust (
    int i, int j, int k,
    const Array4<const Real>& u_comp_view,
    const Array4<const Real>& v_comp_view,
    const Array4<const Real>& w_comp_view,
    const Array4<const EBCellFlag>& u_cell_flag,
    const Array4<const EBCellFlag>& v_cell_flag,
    const Array4<const EBCellFlag>& w_cell_flag,
    const Array4<const Real>& u_vol_centroid,
    const Array4<const Real>& v_vol_centroid,
    const Array4<const Real>& w_vol_centroid,
    const Array4<const Real>& u_volume_fraction,
    const Array4<const Real>& v_volume_fraction,
    const Array4<const Real>& w_volume_fraction,
    const Array4<const Real>& momentum_vol_frac,
    const Array4<const Real>& momentum_area_frac_x,
    const Array4<const Real>& momentum_area_frac_y,
    const Array4<const Real>& momentum_area_frac_z,
    const Array4<const Real>& momentum_bndry_centroid,
    const Array4<const Real>& momentum_bndry_normal,
    const Array4<const Real>& momentum_stress_eb13,
    const Array4<const Real>& momentum_stress_eb23,
    Real dx, Real dy, Real dz, Real vol, Real visc_eff) noexcept
{
    static_assert(MomentumDir >= 0 && MomentumDir < AMREX_SPACEDIM);
    static_assert(WallKind == EBWallCondition::NoSlipWall ||
                  WallKind == EBWallCondition::SurfaceBoundary);

    RealVect bndry_centroid_eb {momentum_bndry_centroid(i,j,k,0), momentum_bndry_centroid(i,j,k,1), momentum_bndry_centroid(i,j,k,2)};

    Real nx = momentum_bndry_normal(i,j,k,0);
    Real ny = momentum_bndry_normal(i,j,k,1);
    Real nz = momentum_bndry_normal(i,j,k,2);

    Real Tangential_u {zero};
    Real Tangential_v {zero};
    Real Tangential_w {zero};

    if constexpr (WallKind == EBWallCondition::SurfaceBoundary) {
        Real velx;
        Real vely;
        Real velz;

        if constexpr (MomentumDir == 0) {
            velx = u_comp_view(i,j,k);
            vely = (v_volume_fraction(i-1,j  ,k) * v_comp_view(i-1,j  ,k) + v_volume_fraction(i,j  ,k) * v_comp_view(i,j  ,k)
                  + v_volume_fraction(i-1,j+1,k) * v_comp_view(i-1,j+1,k) + v_volume_fraction(i,j+1,k) * v_comp_view(i,j+1,k))
                  / (v_volume_fraction(i-1,j,k) + v_volume_fraction(i,j,k) + v_volume_fraction(i-1,j+1,k) + v_volume_fraction(i,j+1,k));
            velz = (w_volume_fraction(i-1,j,k  ) * w_comp_view(i-1,j,k  ) + w_volume_fraction(i,j,k  ) * w_comp_view(i,j,k  )
                  + w_volume_fraction(i-1,j,k+1) * w_comp_view(i-1,j,k+1) + w_volume_fraction(i,j,k+1) * w_comp_view(i,j,k+1))
                  / (w_volume_fraction(i-1,j,k) + w_volume_fraction(i,j,k) + w_volume_fraction(i-1,j,k+1) + w_volume_fraction(i,j,k+1));
        } else if constexpr (MomentumDir == 1) {
            velx = (u_volume_fraction(i  ,j-1,k) * u_comp_view(i  ,j-1,k) + u_volume_fraction(i+1,j-1,k) * u_comp_view(i+1,j-1,k)
                  + u_volume_fraction(i+1,j  ,k) * u_comp_view(i+1,j  ,k) + u_volume_fraction(i  ,j  ,k) * u_comp_view(i  ,j  ,k))
                  / (u_volume_fraction(i,j-1,k) + u_volume_fraction(i+1,j-1,k) + u_volume_fraction(i+1,j,k) + u_volume_fraction(i,j,k));
            vely = v_comp_view(i,j,k);
            velz = (w_volume_fraction(i,j-1,k  ) * w_comp_view(i,j-1,k  ) + w_volume_fraction(i,j,k  ) * w_comp_view(i,j,k  )
                  + w_volume_fraction(i,j  ,k+1) * w_comp_view(i,j  ,k+1) + w_volume_fraction(i,j-1,k+1) * w_comp_view(i,j-1,k+1))
                  / (w_volume_fraction(i,j-1,k) + w_volume_fraction(i,j,k) + w_volume_fraction(i,j,k+1) + w_volume_fraction(i,j-1,k+1));
        } else {
            velx = (u_volume_fraction(i  ,j,k-1) * u_comp_view(i  ,j,k-1) + u_volume_fraction(i+1,j,k-1) * u_comp_view(i+1,j,k-1)
                  + u_volume_fraction(i+1,j,k  ) * u_comp_view(i+1,j,k  ) + u_volume_fraction(i  ,j,k  ) * u_comp_view(i  ,j,k  ))
                  / (u_volume_fraction(i,j,k-1) + u_volume_fraction(i+1,j,k-1) + u_volume_fraction(i+1,j,k) + u_volume_fraction(i,j,k));
            vely = (v_volume_fraction(i,j  ,k-1) * v_comp_view(i,j  ,k-1) + v_volume_fraction(i,j+1,k-1) * v_comp_view(i,j+1,k-1)
                  + v_volume_fraction(i,j+1,k  ) * v_comp_view(i,j+1,k  ) + v_volume_fraction(i,j  ,k  ) * v_comp_view(i,j  ,k  ))
                  / (v_volume_fraction(i,j,k-1) + v_volume_fraction(i,j+1,k-1) + v_volume_fraction(i,j+1,k) + v_volume_fraction(i,j,k));
            velz = w_comp_view(i,j,k);
        }

        Real vel_normal_dot = velx * nx + vely * ny + velz * nz;
        Tangential_u = velx - vel_normal_dot * nx;
        Tangential_v = vely - vel_normal_dot * ny;
        Tangential_w = velz - vel_normal_dot * nz;
    }

    GpuArray<Real,AMREX_SPACEDIM> wall_slopes_u;
    GpuArray<Real,AMREX_SPACEDIM> wall_slopes_v;
    GpuArray<Real,AMREX_SPACEDIM> wall_slopes_w;

    if constexpr (MomentumDir == 0) {
        wall_slopes_u = atmsim_compute_slopes_eb_Dirichlet          (                         dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_u, u_comp_view, u_vol_centroid, u_cell_flag);
        wall_slopes_v = atmsim_compute_slopes_eb_Dirichlet_staggered<Vars::xvel,Vars::yvel>(dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_v, v_comp_view, v_vol_centroid, v_cell_flag);
        wall_slopes_w = atmsim_compute_slopes_eb_Dirichlet_staggered<Vars::xvel,Vars::zvel>(dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_w, w_comp_view, w_vol_centroid, w_cell_flag);
    } else if constexpr (MomentumDir == 1) {
        wall_slopes_u = atmsim_compute_slopes_eb_Dirichlet_staggered<Vars::yvel,Vars::xvel>(dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_u, u_comp_view, u_vol_centroid, u_cell_flag);
        wall_slopes_v = atmsim_compute_slopes_eb_Dirichlet          (                         dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_v, v_comp_view, v_vol_centroid, v_cell_flag);
        wall_slopes_w = atmsim_compute_slopes_eb_Dirichlet_staggered<Vars::yvel,Vars::zvel>(dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_w, w_comp_view, w_vol_centroid, w_cell_flag);
    } else {
        wall_slopes_u = atmsim_compute_slopes_eb_Dirichlet_staggered<Vars::zvel,Vars::xvel>(dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_u, u_comp_view, u_vol_centroid, u_cell_flag);
        wall_slopes_v = atmsim_compute_slopes_eb_Dirichlet_staggered<Vars::zvel,Vars::yvel>(dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_v, v_comp_view, v_vol_centroid, v_cell_flag);
        wall_slopes_w = atmsim_compute_slopes_eb_Dirichlet          (                         dx, dy, dz, i, j, k, bndry_centroid_eb, Tangential_w, w_comp_view, w_vol_centroid, w_cell_flag);
    }

    Real dudx = wall_slopes_u[0];
    Real dudy = wall_slopes_u[1];
    Real dudz = wall_slopes_u[2];
    Real dvdx = wall_slopes_v[0];
    Real dvdy = wall_slopes_v[1];
    Real dvdz = wall_slopes_v[2];
    Real dwdx = wall_slopes_w[0];
    Real dwdy = wall_slopes_w[1];
    Real dwdz = wall_slopes_w[2];

    Real divergence = dudx + dvdy + dwdz;
    Real momentum_normal_grad;

    if constexpr (WallKind == EBWallCondition::NoSlipWall) {
        if constexpr (MomentumDir == 0) {
            Real stress11_eb = dudx - divergence / three;
            Real stress12_eb = half_value * (dudy + dvdx);
            Real stress13_eb = half_value * (dudz + dwdx);
            momentum_normal_grad = -visc_eff * (nx * stress11_eb + ny * stress12_eb + nz * stress13_eb);
        } else if constexpr (MomentumDir == 1) {
            Real stress22_eb = dvdy - divergence / three;
            Real stress12_eb = half_value * (dudy + dvdx);
            Real stress23_eb = half_value * (dvdz + dwdy);
            momentum_normal_grad = -visc_eff * (nx * stress12_eb + ny * stress22_eb + nz * stress23_eb);
        } else {
            Real stress33_eb = dwdz - divergence / three;
            Real stress13_eb = half_value * (dudz + dwdx);
            Real stress23_eb = half_value * (dvdz + dwdy);
            momentum_normal_grad = -visc_eff * (nx * stress13_eb + ny * stress23_eb + nz * stress33_eb);
        }
    } else {
        Real stress11_eb = dudx - divergence / three;
        Real stress22_eb = dvdy - divergence / three;
        Real stress33_eb = dwdz - divergence / three;
        Real stress12_eb = half_value * (dudy + dvdx);
        Real stress13_eb = half_value * (dudz + dwdx);
        Real stress23_eb = half_value * (dvdz + dwdy);

        Real tauzz = visc_eff * ( nx*nx*stress11_eb + ny*ny*stress22_eb + nz*nz*stress33_eb
                              + two * (nx*ny*stress12_eb + ny*nz*stress23_eb + nx*nz*stress13_eb) );

        Real tangent1_x, tangent1_y, tangent1_z, tangent2_x, tangent2_y, tangent2_z;
        make_tangent_basis(nx, ny, nz, tangent1_x, tangent1_y, tangent1_z, tangent2_x, tangent2_y, tangent2_z);

        if constexpr (MomentumDir == 0) {
            momentum_normal_grad = -tangent1_x * momentum_stress_eb13(i,j,k) - tangent2_x * momentum_stress_eb23(i,j,k) - nx * tauzz;
        } else if constexpr (MomentumDir == 1) {
            momentum_normal_grad = -tangent1_y * momentum_stress_eb13(i,j,k) - tangent2_y * momentum_stress_eb23(i,j,k) - ny * tauzz;
        } else {
            momentum_normal_grad = -tangent1_z * momentum_stress_eb13(i,j,k) - tangent2_z * momentum_stress_eb23(i,j,k) - nz * tauzz;
        }
    }

    Real axm = momentum_area_frac_x(i  ,j  ,k  );
    Real axp = momentum_area_frac_x(i+1,j  ,k  );
    Real aym = momentum_area_frac_y(i  ,j  ,k  );
    Real ayp = momentum_area_frac_y(i  ,j+1,k  );
    Real azm = momentum_area_frac_z(i  ,j  ,k  );
    Real azp = momentum_area_frac_z(i  ,j  ,k+1);

    Real adx = (axm-axp) * dy * dz;
    Real ady = (aym-ayp) * dx * dz;
    Real adz = (azm-azp) * dx * dy;
    Real barea = std::sqrt(adx*adx + ady*ady + adz*adz);

    return barea * momentum_normal_grad / (vol * momentum_vol_frac(i,j,k));
}

template <int MomentumDir, EBWallCondition WallKind>
void launch_eb_wall_adjust (
    Box const& bx,
    [[maybe_unused]] eb_::CutSiteCoords const& cut_cell_list,
    Array4<Real> const& momentum_rhs,
    const Array4<const Real>& u_comp_view,
    const Array4<const Real>& v_comp_view,
    const Array4<const Real>& w_comp_view,
    const Array4<const EBCellFlag>& u_cell_flag,
    const Array4<const EBCellFlag>& v_cell_flag,
    const Array4<const EBCellFlag>& w_cell_flag,
    const Array4<const Real>& u_vol_centroid,
    const Array4<const Real>& v_vol_centroid,
    const Array4<const Real>& w_vol_centroid,
    const Array4<const Real>& u_volume_fraction,
    const Array4<const Real>& v_volume_fraction,
    const Array4<const Real>& w_volume_fraction,
    const Array4<const Real>& momentum_vol_frac,
    const Array4<const Real>& momentum_area_frac_x,
    const Array4<const Real>& momentum_area_frac_y,
    const Array4<const Real>& momentum_area_frac_z,
    const Array4<const Real>& momentum_bndry_centroid,
    const Array4<const Real>& momentum_bndry_normal,
    const Array4<const Real>& momentum_stress_eb13,
    const Array4<const Real>& momentum_stress_eb23,
    Real dx, Real dy, Real dz, Real vol, Real visc_eff) noexcept
{
    static_assert(MomentumDir >= 0 && MomentumDir < AMREX_SPACEDIM);

#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion()) {
        Dim3 const* const cut_cell_list_ptr = cut_cell_list.data();
        int const cut_cell_count = static_cast<int>(cut_cell_list.size());
        ParallelFor(cut_cell_count, [=] AMREX_GPU_DEVICE (int cut_cell_index) noexcept {
            Dim3 const cell = cut_cell_list_ptr[cut_cell_index];
            if (!bx.contains(cell)) { return; }
            momentum_rhs(cell.x,cell.y,cell.z) -= eb_wall_adjust<MomentumDir,WallKind>(
                cell.x, cell.y, cell.z, u_comp_view, v_comp_view, w_comp_view,
                u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
                u_volume_fraction, v_volume_fraction, w_volume_fraction, momentum_vol_frac,
                momentum_area_frac_x, momentum_area_frac_y, momentum_area_frac_z, momentum_bndry_centroid, momentum_bndry_normal,
                momentum_stress_eb13, momentum_stress_eb23, dx, dy, dz, vol, visc_eff);
        });
        return;
    }
#endif

    Array4<const EBCellFlag> momentum_cell_flag;
    if constexpr (MomentumDir == 0) {
        momentum_cell_flag = u_cell_flag;
    } else if constexpr (MomentumDir == 1) {
        momentum_cell_flag = v_cell_flag;
    } else {
        momentum_cell_flag = w_cell_flag;
    }

    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        if (!momentum_cell_flag(i,j,k).isSingleValued()) { return; }
        momentum_rhs(i,j,k) -= eb_wall_adjust<MomentumDir,WallKind>(
            i, j, k, u_comp_view, v_comp_view, w_comp_view,
            u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
            u_volume_fraction, v_volume_fraction, w_volume_fraction, momentum_vol_frac,
            momentum_area_frac_x, momentum_area_frac_y, momentum_area_frac_z, momentum_bndry_centroid, momentum_bndry_normal,
            momentum_stress_eb13, momentum_stress_eb23, dx, dy, dz, vol, visc_eff);
    });
}

}
using namespace atmsim_detail_DiffusionSrcForMom_EB;

void
ApplyMomentumDiffusion_EB (const MFIter& mfi,
                    [[maybe_unused]] const Box& domain,
                    const Box& bxx, const Box& bxy , const Box& bxz,
                    const Array4<Real>& x_momentum_tendency  ,
                    const Array4<Real>& y_momentum_tendency  ,
                    const Array4<Real>& z_momentum_tendency  ,
                    const Array4<const Real>& u_comp_view,
                    const Array4<const Real>& v_comp_view,
                    const Array4<const Real>& w_comp_view,
                    const Array4<const Real>& stress_xx,
                    const Array4<const Real>& stress_yy,
                    const Array4<const Real>& stress_zz,
                    const Array4<const Real>& shear_stress_12,
                    const Array4<const Real>& stress13_mf,
                    const Array4<const Real>& stress23_mf,
                    const Array4<const Real>& eb_u_stress_xz,
                    const Array4<const Real>& eb_u_stress_yz,
                    const Array4<const Real>& eb_v_stress_xz,
                    const Array4<const Real>& eb_v_stress_yz,
                    const Array4<const Real>& eb_w_stress_xz,
                    const Array4<const Real>& eb_w_stress_yz,
                    const Real* dx_arr,
                    const GpuArray<Real, AMREX_SPACEDIM>& dxInv,
                    const Array4<const Real>& mf_scale_x,
                    const Array4<const Real>& mapfac_ux,
                    const Array4<const Real>& mf_v_xface,
                    const Array4<const Real>& mf_scale_y,
                    const Array4<const Real>& mf_u_yface,
                    const Array4<const Real>& mapfac_vy,
                    const SolverSettings& solveConfig,
                    const eb_& ebfact,
                   [[maybe_unused]] const BCRec* d_bcrec_ptr)
{
    BL_PROFILE_VAR("ApplyMomentumDiffusion_EB()",ApplyMomentumDiffusion_EB);

    DiffusionSettings dc = solveConfig.diffusionSettings;
    const bool l_const_kinematic_visc = ( dc.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity );
    Real visc_eff = (l_const_kinematic_visc) ? two * dc.shear_viscosity / dc.transport_ref_density
                                     : two * dc.shear_viscosity;

    auto dxinv = dxInv[0], dyinv = dxInv[1], dzinv = dxInv[2];
    Real dx = dx_arr[0], dy = dx_arr[1], dz = dx_arr[2];
    Real vol = dx * dy * dz;

    EBSettings ebSettings = solveConfig.ebSettings;
    const bool l_stick_wall = (ebSettings.eb_wall_condition == EBWallCondition::NoSlipWall);
    const bool l_similarity_wall = (ebSettings.eb_wall_condition == EBWallCondition::SurfaceBoundary);
    const bool l_pinned_x = solveConfig.diffusionSettings.eb_diffusion_restrict_x;
    const bool l_pinned_y = solveConfig.diffusionSettings.eb_diffusion_restrict_y;
    const bool l_pinned_z = solveConfig.diffusionSettings.eb_diffusion_restrict_z;

    const auto* xface_factory = ebfact.get_xface_factory();
    const auto* yface_factory = ebfact.get_yface_factory();
    const auto* zface_factory = ebfact.fetch_w_face_factory();

    auto const& u_cut_cell_list = ebfact.get_u_cut_cell_list(mfi.index());
    auto const& v_cut_cell_list = ebfact.get_v_cut_cell_list(mfi.index());
    auto const& w_cut_cell_list = ebfact.get_w_cut_cell_list(mfi.index());

    const auto& u_flag_data = xface_factory->getMultiEBCellFlagFab()[mfi];
    const auto& v_flag_data = yface_factory->getMultiEBCellFlagFab()[mfi];
    const auto& w_flag_data = zface_factory->getMultiEBCellFlagFab()[mfi];

    FabType u_fab_kind = u_flag_data.getType();
    FabType v_fab_kind = v_flag_data.getType();
    FabType w_type = w_flag_data.getType();

    const bool l_wall_treatment = l_stick_wall || l_similarity_wall;
    const bool l_u_adjust = l_wall_treatment && !l_pinned_x &&
                                u_fab_kind == FabType::singlevalued;
    const bool l_v_adjust = l_wall_treatment && !l_pinned_y &&
                                v_fab_kind == FabType::singlevalued;
    const bool l_w_adjust = l_wall_treatment && !l_pinned_z &&
                                w_type == FabType::singlevalued;
    const bool l_any_adjust = l_u_adjust || l_v_adjust || l_w_adjust;

    Array4<const Real> u_vol_frac = xface_factory->getVolFrac().const_array(mfi);
    Array4<const Real> v_vol_frac = yface_factory->getVolFrac().const_array(mfi);
    Array4<const Real> w_face_volume_frac = zface_factory->getVolFrac().const_array(mfi);

    Array4<const EBCellFlag> u_cell_flag = u_flag_data.const_array();
    Array4<const EBCellFlag> v_cell_flag = v_flag_data.const_array();
    Array4<const EBCellFlag> w_cell_flag = w_flag_data.const_array();
    Array4<const Real> u_vol_centroid{};
    Array4<const Real> v_vol_centroid{};
    Array4<const Real> w_vol_centroid{};

    if (l_any_adjust) {
        if (u_fab_kind == FabType::singlevalued) {
            u_vol_centroid = xface_factory->getCentroid().const_array(mfi);
        }
        if (v_fab_kind == FabType::singlevalued) {
            v_vol_centroid = yface_factory->getCentroid().const_array(mfi);
        }
        if (w_type == FabType::singlevalued) {
            w_vol_centroid = zface_factory->getCentroid().const_array(mfi);
        }
    }

    Array4<const Real> u_aperture_x{};
    Array4<const Real> u_aperture_y{};
    Array4<const Real> u_aperture_z{};
    Array4<const Real> v_aperture_x{};
    Array4<const Real> v_aperture_y{};
    Array4<const Real> v_aperture_z{};
    Array4<const Real> w_aperture_x{};
    Array4<const Real> w_aperture_y{};
    Array4<const Real> w_aperture_z{};

    if (u_fab_kind == FabType::singlevalued) {
        u_aperture_x = xface_factory->getAreaFrac()[0]->const_array(mfi);
        u_aperture_y = xface_factory->getAreaFrac()[1]->const_array(mfi);
        u_aperture_z = xface_factory->getAreaFrac()[2]->const_array(mfi);
    }
    if (v_fab_kind == FabType::singlevalued) {
        v_aperture_x = yface_factory->getAreaFrac()[0]->const_array(mfi);
        v_aperture_y = yface_factory->getAreaFrac()[1]->const_array(mfi);
        v_aperture_z = yface_factory->getAreaFrac()[2]->const_array(mfi);
    }
    if (w_type == FabType::singlevalued) {
        w_aperture_x = zface_factory->getAreaFrac()[0]->const_array(mfi);
        w_aperture_y = zface_factory->getAreaFrac()[1]->const_array(mfi);
        w_aperture_z = zface_factory->getAreaFrac()[2]->const_array(mfi);
    }

    Array4<const Real> u_bndry_centroid{};
    Array4<const Real> u_bndry_normal{};
    Array4<const Real> v_bndry_centroid{};
    Array4<const Real> v_bndry_normal{};
    Array4<const Real> w_bndry_centroid{};
    Array4<const Real> w_bndry_normal{};

    if (l_u_adjust) {
        u_bndry_centroid = xface_factory->getBndryCent().const_array(mfi);
        u_bndry_normal = xface_factory->getBndryNormal().const_array(mfi);
    }
    if (l_v_adjust) {
        v_bndry_centroid = yface_factory->getBndryCent().const_array(mfi);
        v_bndry_normal = yface_factory->getBndryNormal().const_array(mfi);
    }
    if (l_w_adjust) {
        w_bndry_centroid = zface_factory->getBndryCent().const_array(mfi);
        w_bndry_normal = zface_factory->getBndryNormal().const_array(mfi);
    }

    const Array4<const Real> dummy_real{};

    if (u_fab_kind == FabType::regular) {

        ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

            Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

            x_momentum_tendency(i,j,k) -= ( (stress_xx(i  , j  , k  ) - stress_xx(i-1, j  , k  ) ) * dxinv * map_area_factor
                                + (shear_stress_12(i  , j+1, k  ) - shear_stress_12(i  , j  , k  ) ) * dyinv * map_area_factor
                                + (stress13_mf(i  , j  , k+1) - stress13_mf(i  , j  , k  ) ) * dzinv );
        });

    } else if (u_fab_kind == FabType::singlevalued) {

        ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            EBCellFlag const cell_flag = u_cell_flag(i,j,k);

            if (cell_flag.isRegular()) {
                Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

                x_momentum_tendency(i,j,k) -= ( (stress_xx(i  , j  , k  ) - stress_xx(i-1, j  , k  ) ) * dxinv * map_area_factor
                                    + (shear_stress_12(i  , j+1, k  ) - shear_stress_12(i  , j  , k  ) ) * dyinv * map_area_factor
                                    + (stress13_mf(i  , j  , k+1) - stress13_mf(i  , j  , k  ) ) * dzinv );
            } else if (cell_flag.isSingleValued()) {
                Real vfrac = u_vol_frac(i,j,k);
                if (vfrac <= zero) { return; }

                Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

                Real diffTendency  = ( (stress_xx(i  , j  , k  ) * u_aperture_x(i+1,j  ,k  )
                                    -  stress_xx(i-1, j  , k  ) * u_aperture_x(i  ,j  ,k  ) ) * dxinv * map_area_factor
                                    + (shear_stress_12(i  , j+1, k  ) * u_aperture_y(i  ,j+1,k  )
                                    -  shear_stress_12(i  , j  , k  ) * u_aperture_y(i  ,j  ,k  ) ) * dyinv * map_area_factor
                                    + (stress13_mf(i  , j  , k+1) * u_aperture_z(i  ,j  ,k+1)
                                    -  stress13_mf(i  , j  , k  ) * u_aperture_z(i  ,j  ,k  )) * dzinv );
                diffTendency      /= vfrac;

                x_momentum_tendency(i,j,k) -= diffTendency;
            }
        });
    }

    if (l_u_adjust) {
        if (l_stick_wall) {
            launch_eb_wall_adjust<0,EBWallCondition::NoSlipWall>(
                bxx, u_cut_cell_list, x_momentum_tendency, u_comp_view, v_comp_view, w_comp_view,
                u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
                dummy_real, dummy_real, dummy_real, u_vol_frac,
                u_aperture_x, u_aperture_y, u_aperture_z, u_bndry_centroid, u_bndry_normal,
                dummy_real, dummy_real, dx, dy, dz, vol, visc_eff);
        } else {
            launch_eb_wall_adjust<0,EBWallCondition::SurfaceBoundary>(
                bxx, u_cut_cell_list, x_momentum_tendency, u_comp_view, v_comp_view, w_comp_view,
                u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
                u_vol_frac, v_vol_frac, w_face_volume_frac, u_vol_frac,
                u_aperture_x, u_aperture_y, u_aperture_z, u_bndry_centroid, u_bndry_normal,
                eb_u_stress_xz, eb_u_stress_yz, dx, dy, dz, vol, visc_eff);
        }
    }

    if (v_fab_kind == FabType::regular) {

        ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

            Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

            y_momentum_tendency(i,j,k) -= ( (shear_stress_12(i+1, j  , k  ) - shear_stress_12(i  , j  , k  ) ) * dxinv * map_area_factor
                                + (stress_yy(i  , j  , k  ) - stress_yy(i  , j-1, k  ) ) * dyinv * map_area_factor
                                + (stress23_mf(i  , j  , k+1) - stress23_mf(i  , j  , k  ) ) * dzinv );
        });
    } else if (v_fab_kind == FabType::singlevalued) {

        ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            EBCellFlag const cell_flag = v_cell_flag(i,j,k);

            if (cell_flag.isRegular()) {
                Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

                y_momentum_tendency(i,j,k) -= ( (shear_stress_12(i+1, j  , k  ) - shear_stress_12(i  , j  , k  ) ) * dxinv * map_area_factor
                                    + (stress_yy(i  , j  , k  ) - stress_yy(i  , j-1, k  ) ) * dyinv * map_area_factor
                                    + (stress23_mf(i  , j  , k+1) - stress23_mf(i  , j  , k  ) ) * dzinv );
            } else if (cell_flag.isSingleValued()) {
                Real vfrac = v_vol_frac(i,j,k);
                if (vfrac <= zero) { return; }

                Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

                Real diffTendency  = ( (shear_stress_12(i+1, j  , k  ) * v_aperture_x(i+1,j  ,k  )
                                    -  shear_stress_12(i  , j  , k  ) * v_aperture_x(i  ,j  ,k  ) ) * dxinv * map_area_factor
                                    + (stress_yy(i  , j  , k  ) * v_aperture_y(i  ,j+1,k  )
                                    -  stress_yy(i  , j-1, k  ) * v_aperture_y(i  ,j  ,k  ) ) * dyinv * map_area_factor
                                    + (stress23_mf(i  , j  , k+1) * v_aperture_z(i  ,j  ,k+1)
                                    -  stress23_mf(i  , j  , k  ) * v_aperture_z(i  ,j  ,k  ) ) * dzinv );
                diffTendency      /= vfrac;

                y_momentum_tendency(i,j,k) -= diffTendency;
            }
        });
    }

    if (l_v_adjust) {
        if (l_stick_wall) {
            launch_eb_wall_adjust<1,EBWallCondition::NoSlipWall>(
                bxy, v_cut_cell_list, y_momentum_tendency, u_comp_view, v_comp_view, w_comp_view,
                u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
                dummy_real, dummy_real, dummy_real, v_vol_frac,
                v_aperture_x, v_aperture_y, v_aperture_z, v_bndry_centroid, v_bndry_normal,
                dummy_real, dummy_real, dx, dy, dz, vol, visc_eff);
        } else {
            launch_eb_wall_adjust<1,EBWallCondition::SurfaceBoundary>(
                bxy, v_cut_cell_list, y_momentum_tendency, u_comp_view, v_comp_view, w_comp_view,
                u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
                u_vol_frac, v_vol_frac, w_face_volume_frac, v_vol_frac,
                v_aperture_x, v_aperture_y, v_aperture_z, v_bndry_centroid, v_bndry_normal,
                eb_v_stress_xz, eb_v_stress_yz, dx, dy, dz, vol, visc_eff);
        }
    }

    if (w_type == FabType::regular) {

        ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {

            Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

            z_momentum_tendency(i,j,k) -= ( (stress13_mf(i+1, j  , k  ) - stress13_mf(i  , j  , k  ) ) * dxinv * map_area_factor
                                + (stress23_mf(i  , j+1, k  ) - stress23_mf(i  , j  , k  ) ) * dyinv * map_area_factor
                                + (stress_zz(i  , j  , k  ) - stress_zz(i  , j  , k-1) ) * dzinv );
        });

    } else if (w_type == FabType::singlevalued) {

        ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            EBCellFlag const cell_flag = w_cell_flag(i,j,k);

            if (cell_flag.isRegular()) {
                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                z_momentum_tendency(i,j,k) -= ( (stress13_mf(i+1, j  , k  ) - stress13_mf(i  , j  , k  ) ) * dxinv * map_area_factor
                                    + (stress23_mf(i  , j+1, k  ) - stress23_mf(i  , j  , k  ) ) * dyinv * map_area_factor
                                    + (stress_zz(i  , j  , k  ) - stress_zz(i  , j  , k-1) ) * dzinv );
            } else if (cell_flag.isSingleValued()) {
                Real vfrac = w_face_volume_frac(i,j,k);
                if (vfrac <= zero) { return; }

                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                Real diffTendency  = ( (stress13_mf(i+1, j  , k  ) * w_aperture_x(i+1,j  ,k  )
                                    -  stress13_mf(i  , j  , k  ) * w_aperture_x(i  ,j  ,k  ) ) * dxinv * map_area_factor
                                    + (stress23_mf(i  , j+1, k  ) * w_aperture_y(i  ,j+1,k  )
                                    -  stress23_mf(i  , j  , k  ) * w_aperture_y(i  ,j  ,k  ) ) * dyinv * map_area_factor
                                    + (stress_zz(i  , j  , k  ) * w_aperture_z(i  ,j  ,k+1)
                                    -  stress_zz(i  , j  , k-1) * w_aperture_z(i  ,j  ,k  ) ) * dzinv );
                diffTendency      /= vfrac;

                z_momentum_tendency(i,j,k) -= diffTendency;
            }
        });
    }

    if (l_w_adjust) {
        if (l_stick_wall) {
            launch_eb_wall_adjust<2,EBWallCondition::NoSlipWall>(
                bxz, w_cut_cell_list, z_momentum_tendency, u_comp_view, v_comp_view, w_comp_view,
                u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
                dummy_real, dummy_real, dummy_real, w_face_volume_frac,
                w_aperture_x, w_aperture_y, w_aperture_z, w_bndry_centroid, w_bndry_normal,
                dummy_real, dummy_real, dx, dy, dz, vol, visc_eff);
        } else {
            launch_eb_wall_adjust<2,EBWallCondition::SurfaceBoundary>(
                bxz, w_cut_cell_list, z_momentum_tendency, u_comp_view, v_comp_view, w_comp_view,
                u_cell_flag, v_cell_flag, w_cell_flag, u_vol_centroid, v_vol_centroid, w_vol_centroid,
                u_vol_frac, v_vol_frac, w_face_volume_frac, w_face_volume_frac,
                w_aperture_x, w_aperture_y, w_aperture_z, w_bndry_centroid, w_bndry_normal,
                eb_w_stress_xz, eb_w_stress_yz, dx, dy, dz, vol, visc_eff);
        }
    }
}
