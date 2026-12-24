#include "ATMSIM.H"
#include "ATMSIM_Utils.H"

using namespace amrex;

void ATMSIM::evaluate_flux_divergence (int lev, MultiFab& rhs,
                              Array<MultiFab const*,AMREX_SPACEDIM> rho0_face_const,
                              MultiFab const& mf_scale_x, MultiFab const& mf_scale_y,
                              MultiFab const& mf_v_xface, MultiFab const& mf_u_yface,
                              MultiFab const& xarea_in, MultiFab const& yarea_in,
                              MultiFab const& jacobian_det_in,
                              Geometry const& level_geometry)
{
    BL_PROFILE("ATMSIM::evaluate_flux_divergence()");

    auto dxInv = level_geometry.InvCellSizeArray();

    if (solveConfig.terrain_mode == TerrainKind::EB)
    {
        bool already_on_centroids = true;
        EB_computeDivergence(rhs, rho0_face_const, level_geometry, already_on_centroids);
    }
    else if (SolverSettings::grid_kind == MeshType::UniformSpacing && !any_mapfac_not_unity(lev))
    {
        computeDivergence(rhs, rho0_face_const, level_geometry);
    }
    else
    {
        for ( MFIter mfi(rhs,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box bx = mfi.tilebox();
            const Array4<Real const>& ref_momentum_u_arr = rho0_face_const[0]->const_array(mfi);
            const Array4<Real const>& ref_momentum_v_arr = rho0_face_const[1]->const_array(mfi);
            const Array4<Real const>& ref_momentum_w_arr = rho0_face_const[2]->const_array(mfi);
            const Array4<Real      >&   rhs_arr = rhs.array(mfi);

            const Array4<Real const>&      mf_scale_x_arr = mf_scale_x.const_array(mfi);
            const Array4<Real const>&      mf_scale_y_arr = mf_scale_y.const_array(mfi);
            const Array4<Real const>&      mapfac_vx_arr = mf_v_xface.const_array(mfi);
            const Array4<Real const>&      mapfac_uy_arr = mf_u_yface.const_array(mfi);

            if (SolverSettings::grid_kind == MeshType::GradedSpacing)
            {
                Real* dz_profile_ptr = stretch_dz_dev[lev].data();
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    Real reciprocal_dz = one/dz_profile_ptr[k];
                    Real map_area_factor   = mf_scale_x_arr(i,j,0) * mf_scale_y_arr(i,j,0);
                    rhs_arr(i,j,k) = (  (ref_momentum_u_arr(i+1,j  ,k  )/mapfac_uy_arr(i+1,j,0) - ref_momentum_u_arr(i,j,k)/mapfac_uy_arr(i,j,0)) * dxInv[0]
                                       +(ref_momentum_v_arr(i  ,j+1,k  )/mapfac_vx_arr(i,j+1,0) - ref_momentum_v_arr(i,j,k)/mapfac_vx_arr(i,j,0)) * dxInv[1]
                                       +(ref_momentum_w_arr(i  ,j  ,k+1)/map_area_factor           - ref_momentum_w_arr(i,j,k)/map_area_factor        ) * reciprocal_dz  ) * map_area_factor;
                });
            }
            else
            {
                const Array4<Real const>& x_metric_arr = xarea_in.const_array(mfi);
                const Array4<Real const>& y_metric_arr = yarea_in.const_array(mfi);
                const Array4<Real const>& jacobian_arr = jacobian_det_in.const_array(mfi);

                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    Real map_area_factor = mf_scale_x_arr(i,j,0) * mf_scale_y_arr(i,j,0);
                    rhs_arr(i,j,k) = ( ( x_metric_arr(i+1,j,k)*ref_momentum_u_arr(i+1,j,k)/mapfac_uy_arr(i+1,j,0)
                                        -x_metric_arr(i  ,j,k)*ref_momentum_u_arr(i  ,j,k)/mapfac_uy_arr(i  ,j,0)  ) * dxInv[0]
                                     + ( y_metric_arr(i,j+1,k)*ref_momentum_v_arr(i,j+1,k)/mapfac_vx_arr(i,j+1,0)
                                        -y_metric_arr(i,j  ,k)*ref_momentum_v_arr(i,j  ,k)/mapfac_vx_arr(i,j  ,0)  ) * dxInv[1]
                                      +(                 ref_momentum_w_arr(i,j,k+1)/map_area_factor
                                        -                ref_momentum_w_arr(i,j,k  )/map_area_factor            ) * dxInv[2] ) * map_area_factor / jacobian_arr(i,j,k);
                });
            }
        }
    }
}
