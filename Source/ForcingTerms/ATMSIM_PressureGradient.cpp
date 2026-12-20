#include <limits>

#include <AMReX_MultiFab.H>
#include <AMReX_ArrayLim.H>
#include "AMReX_BCRec.H"

#include "ATMSIM.H"
#include "ATMSIM_SourceTermHeaders.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_Utils.H"
#include "ATMSIM_EMBBOUND.H"
#include <AtmSim_EmbBoundSlopes.H>

using namespace amrex;

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
Real
vertical_gradient_cc (int i, int j, int k,
         int klo, int khi,
         const Array4<const Real>& moisture_arr,
         const Array4<const Real>& center_height_arr)
{
    int km = (k == klo) ? k : k-1;
    int kp = (k == khi) ? k : k+1;
    if (kp == km) { return zero; }
    return (moisture_arr(i,j,kp) - moisture_arr(i,j,km)) / (center_height_arr(i,j,kp) - center_height_arr(i,j,km));
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
Real
vertical_gradient_cc_onesided (const GpuArray<Real,3>& q,
                  const GpuArray<Real,3>& z)
{
    Real a = z[1] - z[0];
    Real b = z[2] - z[0];
    return - (a + b) / (a * b)       * q[0]
           +  b      / (a * (b - a)) * q[1]
           -  a      / (b * (b - a)) * q[2];
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
Real
column_pressure_gradient_z (int i, int j, int k,
                            int klo, int khi, bool wide_edge_stencil,
                            const Array4<const Real>& scalar_view_arr,
                            const Array4<const Real>& center_height_arr)
{
    if (wide_edge_stencil && (k==klo || k==khi)) {
        const int sgn = (k==klo) ? 1 : -1;
        const GpuArray<Real,3> q {scalar_view_arr(i,j,k), scalar_view_arr(i,j,k+sgn), scalar_view_arr(i,j,k+2*sgn)};
        const GpuArray<Real,3> z {center_height_arr(i,j,k), center_height_arr(i,j,k+sgn), center_height_arr(i,j,k+2*sgn)};
        return vertical_gradient_cc_onesided(q, z);
    } else if (k==klo) {
        Real layer_height = center_height_arr(i,j,k+1) - center_height_arr(i,j,k  );
        return (scalar_view_arr(i,j,k+1) - scalar_view_arr(i,j,k  )) / layer_height;
    } else if (k==khi) {
        Real layer_height = center_height_arr(i,j,k  ) - center_height_arr(i,j,k-1);
        return (scalar_view_arr(i,j,k  ) - scalar_view_arr(i,j,k-1)) / layer_height;
    }
    Real layer_height = center_height_arr(i,j,k+1) - center_height_arr(i,j,k-1);
    return (scalar_view_arr(i,j,k+1) - scalar_view_arr(i,j,k-1)) / layer_height;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
Real
hydrostatic_imbalance_cc (int i, int j, int k,
                      int klo, int khi,
                      const Real gravitational_accel,
                      const Array4<const Real>& scalar_view_arr,
                      const Array4<const Real>& density_pert_arr,
                      const Array4<const Real>& center_height_arr)
{
    int km = (k == klo) ? k : k-1;
    int kp = (k == khi) ? k : k+1;
    if (kp == km) { return zero; }
    Real lower_spacing = center_height_arr(i,j,k ) - center_height_arr(i,j,km);
    Real upper_spacing = center_height_arr(i,j,kp) - center_height_arr(i,j,k );
    Real weighted_density_pert = upper_spacing * (density_pert_arr(i,j,kp) + density_pert_arr(i,j,k ))
                     + lower_spacing * (density_pert_arr(i,j,k ) + density_pert_arr(i,j,km));
    return ( (scalar_view_arr(i,j,kp) - scalar_view_arr(i,j,km)) + half_value * gravitational_accel * weighted_density_pert )
           / (center_height_arr(i,j,kp) - center_height_arr(i,j,km));
}

void set_pressure_from_state (const MultiFab& cons,
                             MultiFab& p,
                             int ngrow,
                             bool moisture_active,
                             int domain_klo)
{
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(cons,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box gbx = mfi.growntilebox(IntVect(ngrow,ngrow,ngrow));

        if (gbx.smallEnd(2) < domain_klo) gbx.setSmall(2,domain_klo);
        const Array4<const Real>& cell_values = cons.const_array(mfi);
        const Array4<      Real>& phi_view = p.array(mfi);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real vapor_mix_for_pressure = (moisture_active) ? cell_values(i,j,k,RhoMoist1_comp)/cell_values(i,j,k,ConsDensity_comp) : zero;
            phi_view(i,j,k) = getPressureFromRhoTheta(cell_values(i,j,k,RhoPotTemp_comp),vapor_mix_for_pressure);
        });
    }
}


void make_pressure_grad_pert (int level,
                      const SolverSettings& solveConfig,
                      const Geometry& geom,
                      Vector<MultiFab>& S_data,
                      const MultiFab& background_state,
                      const MultiFab& qt,
                      const MultiFab& z_phys_center,
                      Vector<std::unique_ptr<MultiFab>>& mapfac,
                      const eb_& ebfact,
                      Vector<MultiFab>& pressure_grad)
{
    const bool l_vapor_active  = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const bool l_cut_cell_terrain    = (solveConfig.terrain_mode == TerrainKind::EB);

    const bool l_use_perturbed_pressure = (solveConfig.use_perturb_pressure_grad);

    const bool wraps_z      = solveConfig.dycore_z_periodic_at(geom.isPeriodic(2), level);
    const int  domain_klo      = wraps_z ? std::numeric_limits<int>::lowest()
                                            : geom.Domain().smallEnd(2);
    if (solveConfig.compressibility_mode[level] == CompressionMode::DensityEvolving)
    {
        const bool l_need_density_pert = (solveConfig.pressure_grad_type == PressureGradType::HydroBlended);
        if (l_need_density_pert) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(solveConfig.terrain_mode != TerrainKind::EB,
                "pressure_grad_type HydroBlended is not implemented for EB");
        }

        const int ngrow = (l_cut_cell_terrain) ? 3 : 1;
        MultiFab p(S_data[Vars::cons].boxArray(), S_data[Vars::cons].DistributionMap(), 1, ngrow);

        MultiFab density_pert;
        if (l_need_density_pert) {
            density_pert.define(S_data[Vars::cons].boxArray(), S_data[Vars::cons].DistributionMap(), 1, ngrow);
        }

        set_pressure_from_state(S_data[Vars::cons], p, ngrow, l_vapor_active, domain_klo);

        if (solveConfig.pressure_grad_type == PressureGradType::ChainedGrad && !l_use_perturbed_pressure) {
            compute_pressure_gradient_xy(p,geom,z_phys_center,mapfac,ebfact,pressure_grad,solveConfig);
        }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(S_data[Vars::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box gbx = mfi.growntilebox(IntVect(ngrow,ngrow,ngrow));

            if (gbx.smallEnd(2) < domain_klo) gbx.setSmall(2,domain_klo);
            const Array4<const Real>& reference_state_arr = background_state.const_array(mfi);
            const Array4<      Real>& phi_view = p.array(mfi);
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i,j,k) -= reference_state_arr(i,j,k,ReferenceProfile::pbase_comp);
            });

            if (l_need_density_pert) {
                const Array4<const Real>& cell_values = S_data[Vars::cons].const_array(mfi);
                const Array4<const Real>& total_water_arr    = qt.const_array(mfi);
                const Array4<      Real>& density_pert_arr    = density_pert.array(mfi);
                ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    Real total_moisture_loc = (l_vapor_active) ? total_water_arr(i,j,k) : zero;
                    density_pert_arr(i,j,k) = cell_values(i,j,k,ConsDensity_comp) * (one + total_moisture_loc)
                                  - reference_state_arr(i,j,k,ReferenceProfile::base_density_comp)
                                  * (one + reference_state_arr(i,j,k,ReferenceProfile::base_vapor_comp));
                });
            }
        }

        if (solveConfig.pressure_grad_type == PressureGradType::ChainedGrad && l_use_perturbed_pressure) {
            compute_pressure_gradient_xy(p,geom,z_phys_center,mapfac,ebfact,pressure_grad,solveConfig);
        }

        if (l_need_density_pert) {
            compute_pressure_gradient_hse(p,density_pert,geom,z_phys_center,mapfac,pressure_grad,solveConfig);
        }

        compute_pressure_gradient_z(p,geom,z_phys_center,ebfact,pressure_grad,solveConfig,
                        solveConfig.cell_center_metric_on(level), wraps_z);

    }
}

void
compute_pressure_gradient (int lev,
               const MultiFab& p,
               const Geometry& geom,
               const MultiFab& z_phys_center,
               Vector<std::unique_ptr<MultiFab>>& mapfac,
               const eb_& ebfact,
               Vector<MultiFab>& pressure_grad,
               const SolverSettings& solveConfig)
{
    compute_pressure_gradient_xy(p,geom,z_phys_center,mapfac,ebfact,pressure_grad,solveConfig);
    compute_pressure_gradient_z(p,geom,z_phys_center,ebfact,pressure_grad,solveConfig,solveConfig.cell_center_metric_on(lev));
}

void
compute_pressure_gradient_xy (const MultiFab& p,
                  const Geometry& geom,
                  const MultiFab& z_phys_center,
                  Vector<std::unique_ptr<MultiFab>>& mapfac,
                  const eb_& ebfact,
                  Vector<MultiFab>& pressure_grad,
                  const SolverSettings& solveConfig)
{
    const bool uses_fitted_terrain = (solveConfig.grid_kind != MeshType::UniformSpacing);

    const Box domain = geom.Domain();
    const int domain_klo = domain.smallEnd(2);
    const int domain_khi = domain.bigEnd(2);

    const bool l_wide_edge_stencil = solveConfig.pressure_grad_second_order_boundary && (domain_khi - domain_klo >= 2);

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(p,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);

        const Array4<const Real>& center_height_arr = z_phys_center.const_array(mfi);

        const Array4<const Real>& scalar_view_arr = p.const_array(mfi);

        const Array4<      Real>& pressure_grad_x_arr = pressure_grad[PressureGradIds::gpx].array(mfi);
        const Array4<      Real>& pressure_grad_y_arr = pressure_grad[PressureGradIds::gpy].array(mfi);

        const Array4<const Real>& map_factor_x_arr = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& map_factor_y_arr = mapfac[MapFactorField::v_y]->const_array(mfi);

        if (solveConfig.terrain_mode != TerrainKind::EB) {

            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                Real gpx = dxInv[0] * (scalar_view_arr(i,j,k) - scalar_view_arr(i-1,j,k));

                if (uses_fitted_terrain) {
                    Real metric_xi = (center_height_arr(i,j,k) - center_height_arr(i-1,j,k)) * dxInv[0];

                    const Real pressure_grad_z_hi = column_pressure_gradient_z(i,j,k, domain_klo, domain_khi, l_wide_edge_stencil,
                                                                               scalar_view_arr, center_height_arr);
                    const Real pressure_grad_z_lo = column_pressure_gradient_z(i-1,j,k, domain_klo, domain_khi, l_wide_edge_stencil,
                                                                               scalar_view_arr, center_height_arr);
                    Real pressure_grad_x_metric = metric_xi * half_value * (pressure_grad_z_hi + pressure_grad_z_lo);
                    gpx -= pressure_grad_x_metric;
                }
                pressure_grad_x_arr(i,j,k) = gpx;

                pressure_grad_x_arr(i,j,k) *= map_factor_x_arr(i,j,0);
            },
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                Real gpy = dxInv[1] * (scalar_view_arr(i,j,k) - scalar_view_arr(i,j-1,k));

                if (uses_fitted_terrain) {
                    Real metric_eta = (center_height_arr(i,j,k) - center_height_arr(i,j-1,k)) * dxInv[1];

                    const Real pressure_grad_z_hi = column_pressure_gradient_z(i,j,k, domain_klo, domain_khi, l_wide_edge_stencil,
                                                                               scalar_view_arr, center_height_arr);
                    const Real pressure_grad_z_lo = column_pressure_gradient_z(i,j-1,k, domain_klo, domain_khi, l_wide_edge_stencil,
                                                                               scalar_view_arr, center_height_arr);
                    Real pressure_grad_y_metric = metric_eta * half_value * (pressure_grad_z_hi + pressure_grad_z_lo);
                    gpy -= pressure_grad_y_metric;
                }
                pressure_grad_y_arr(i,j,k) = gpy;

                pressure_grad_y_arr(i,j,k) *= map_factor_y_arr(i,j,0);
            });

        } else {


            const bool l_centroid_fitting = false;

            const Real* dx_arr = geom.CellSize();
            const Real dx = dx_arr[0];
            const Real dy = dx_arr[1];
            const Real dz = dx_arr[2];

            Array4<const EBCellFlag> eb_cell_flags_arr = (ebfact.get_readonly_eb_factory())->getMultiEBCellFlagFab()[mfi].const_array();

            auto const* xface_factory = ebfact.get_xface_factory();
            Array4<const EBCellFlag> u_cell_flag = xface_factory->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const Real      > u_vol_frac = xface_factory->getVolFrac().const_array(mfi);
            bool u_face_partly_covered = (xface_factory->getMultiEBCellFlagFab()[mfi].getType() == FabType::singlevalued);
            Array4<const Real      > u_vol_centroid = u_face_partly_covered ? xface_factory->getCentroid().const_array(mfi) : Array4<const Real>{};

            auto const* yface_factory = ebfact.get_yface_factory();
            Array4<const EBCellFlag> v_cell_flag = yface_factory->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const Real      > v_vol_frac = yface_factory->getVolFrac().const_array(mfi);
            bool v_face_partly_covered = (yface_factory->getMultiEBCellFlagFab()[mfi].getType() == FabType::singlevalued);
            Array4<const Real      > v_vol_centroid = v_face_partly_covered ? yface_factory->getCentroid().const_array(mfi) : Array4<const Real>{};

            if (l_centroid_fitting) {

                ParallelFor(tbx, tby,
                [=] AMREX_GPU_DEVICE(int i, int j, int k)
                {
                    if (u_vol_frac(i,j,k) > zero) {

                        if (u_cell_flag(i,j,k).isSingleValued()) {

                            GpuArray<Real,AMREX_SPACEDIM> slopes;
                            slopes = atmsim_calc_slopes_eb_staggered(Vars::xvel, Vars::cons, dx, dy, dz, i, j, k, scalar_view_arr, u_vol_centroid, u_cell_flag);

                            pressure_grad_x_arr(i,j,k) = slopes[0];

                        } else {
                            pressure_grad_x_arr(i,j,k) = dxInv[0] * (scalar_view_arr(i,j,k) - scalar_view_arr(i-1,j,k));
                        }

                    } else {
                        pressure_grad_x_arr(i,j,k) = zero;
                    }
                },
                [=] AMREX_GPU_DEVICE(int i, int j, int k)
                {
                    if (v_vol_frac(i,j,k) > zero) {

                        if (v_cell_flag(i,j,k).isSingleValued()) {

                            GpuArray<Real,AMREX_SPACEDIM> slopes;
                            slopes = atmsim_calc_slopes_eb_staggered(Vars::yvel, Vars::cons, dx, dy, dz, i, j, k, scalar_view_arr, v_vol_centroid, v_cell_flag);

                            pressure_grad_y_arr(i,j,k) = slopes[1];

                        } else {
                            pressure_grad_y_arr(i,j,k) = dxInv[1] * (scalar_view_arr(i,j,k) - scalar_view_arr(i,j-1,k));
                        }
                    } else {
                        pressure_grad_y_arr(i,j,k) = zero;
                    }
                });

            } else {


                ParallelFor(tbx, tby,
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    if (u_vol_frac(i,j,k) > zero) {

                        if (eb_cell_flags_arr(i,j,k).isCovered()) {
                            if (!eb_cell_flags_arr(i-1,j,k).isCovered() && !eb_cell_flags_arr(i-2,j,k).isCovered() && !eb_cell_flags_arr(i-3,j,k).isCovered()) {
                                pressure_grad_x_arr(i,j,k) = dxInv[0] * (scalar_view_arr(i-3,j,k) - three*scalar_view_arr(i-2,j,k) + two*scalar_view_arr(i-1,j,k));
                            } else {
                                pressure_grad_x_arr(i,j,k) = dxInv[0] * (scalar_view_arr(i-1,j,k) - scalar_view_arr(i-2,j,k));
                            }
                        } else if (eb_cell_flags_arr(i-1,j,k).isCovered()) {
                            if (!eb_cell_flags_arr(i,j,k).isCovered() && !eb_cell_flags_arr(i+1,j,k).isCovered() && !eb_cell_flags_arr(i+2,j,k).isCovered()) {
                                pressure_grad_x_arr(i,j,k) = dxInv[0] * (three*scalar_view_arr(i+1,j,k) - scalar_view_arr(i+2,j,k) - two*scalar_view_arr(i,j,k));
                            } else {
                                pressure_grad_x_arr(i,j,k) = dxInv[0] * (scalar_view_arr(i+1,j,k) - scalar_view_arr(i,j,k));
                            }
                        } else {
                            pressure_grad_x_arr(i,j,k) = dxInv[0] * (scalar_view_arr(i,j,k) - scalar_view_arr(i-1,j,k));
                        }
                    } else {
                        pressure_grad_x_arr(i,j,k) = zero;
                    }
                },
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    if (v_vol_frac(i,j,k) > zero) {
                        if (eb_cell_flags_arr(i,j,k).isCovered()) {
                            if (!eb_cell_flags_arr(i,j-1,k).isCovered() && !eb_cell_flags_arr(i,j-2,k).isCovered() && !eb_cell_flags_arr(i,j-3,k).isCovered()) {
                                pressure_grad_y_arr(i,j,k) = dxInv[1] * (scalar_view_arr(i,j-3,k) - three*scalar_view_arr(i,j-2,k) + two*scalar_view_arr(i,j-1,k));
                            } else {
                                pressure_grad_y_arr(i,j,k) = dxInv[1] * (scalar_view_arr(i,j-1,k) - scalar_view_arr(i,j-2,k));
                            }
                        } else if (eb_cell_flags_arr(i,j-1,k).isCovered()) {
                            if (!eb_cell_flags_arr(i,j,k).isCovered() && !eb_cell_flags_arr(i,j+1,k).isCovered() && !eb_cell_flags_arr(i,j+2,k).isCovered()) {
                                pressure_grad_y_arr(i,j,k) = dxInv[1] * (three*scalar_view_arr(i,j+1,k) - scalar_view_arr(i,j+2,k) - two*scalar_view_arr(i,j,k));
                            } else {
                                pressure_grad_y_arr(i,j,k) = dxInv[1] * (scalar_view_arr(i,j+1,k) - scalar_view_arr(i,j,k));
                            }
                        } else {
                            pressure_grad_y_arr(i,j,k) = dxInv[1] * (scalar_view_arr(i,j,k) - scalar_view_arr(i,j-1,k));
                        }
                    } else {
                        pressure_grad_y_arr(i,j,k) = zero;
                    }
                });

            }

            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                pressure_grad_x_arr(i,j,k) *= map_factor_x_arr(i,j,0);
            },
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                pressure_grad_y_arr(i,j,k) *= map_factor_y_arr(i,j,0);
            });

        }

    }
}

void
compute_pressure_gradient_z (const MultiFab& p,
                 const Geometry& geom,
                 const MultiFab& z_phys_center,
                 const eb_& ebfact,
                 Vector<MultiFab>& pressure_grad,
                 const SolverSettings& solveConfig,
                 bool use_heights_cc,
                 bool wraps_z)
{
    const bool uses_fitted_terrain = use_heights_cc;

    const Box domain = geom.Domain();
    const int domain_klo = domain.smallEnd(2);
    const int domain_khi = domain.bigEnd(2);

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(p,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbz = mfi.nodaltilebox(2);

        if (!wraps_z && tbz.smallEnd(2) == domain_klo) {
            tbz.growLo(2,-1);
        }
        if (!wraps_z && tbz.bigEnd(2) == domain_khi+1) {
            tbz.growHi(2,-1);
        }

        const Array4<const Real>& center_height_arr = z_phys_center.const_array(mfi);

        const Array4<const Real>& scalar_view_arr = p.const_array(mfi);

        const Array4<      Real>& press_grad_z_arr = pressure_grad[PressureGradIds::gpz].array(mfi);

        if (solveConfig.terrain_mode != TerrainKind::EB) {

            ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                press_grad_z_arr(i,j,k) = (uses_fitted_terrain) ?
                    ( scalar_view_arr(i,j,k)-scalar_view_arr(i,j,k-1) ) / ( center_height_arr(i,j,k)-center_height_arr(i,j,k-1) ) :
                    dxInv[2] * ( scalar_view_arr(i,j,k)-scalar_view_arr(i,j,k-1) );
            });

        } else {


            const bool l_centroid_fitting = false;

            const Real* dx_arr = geom.CellSize();
            const Real dx = dx_arr[0];
            const Real dy = dx_arr[1];
            const Real dz = dx_arr[2];

            Array4<const EBCellFlag> eb_cell_flags_arr = (ebfact.get_readonly_eb_factory())->getMultiEBCellFlagFab()[mfi].const_array();

            auto const* zface_factory = ebfact.fetch_w_face_factory();
            Array4<const EBCellFlag> w_cell_flag = zface_factory->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const Real      > w_face_volume_frac = zface_factory->getVolFrac().const_array(mfi);
            bool w_face_partly_covered = (zface_factory->getMultiEBCellFlagFab()[mfi].getType() == FabType::singlevalued);
            Array4<const Real      > w_vol_centroid = w_face_partly_covered ? zface_factory->getCentroid().const_array(mfi) : Array4<Real>{};

            if (l_centroid_fitting) {

                ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k)
                {
                    if (w_face_volume_frac(i,j,k) > zero) {

                        if (w_cell_flag(i,j,k).isSingleValued()) {

                            GpuArray<Real,AMREX_SPACEDIM> slopes;
                            slopes = atmsim_calc_slopes_eb_staggered(Vars::zvel, Vars::cons, dx, dy, dz, i, j, k, scalar_view_arr, w_vol_centroid, w_cell_flag);

                            press_grad_z_arr(i,j,k) = slopes[2];

                        } else {
                            press_grad_z_arr(i,j,k) = dxInv[2] * (scalar_view_arr(i,j,k) - scalar_view_arr(i,j,k-1));
                        }
                    } else {
                        press_grad_z_arr(i,j,k) = zero;
                    }
                });

            } else {


                ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    if (w_face_volume_frac(i,j,k) > zero) {
                        if (eb_cell_flags_arr(i,j,k).isCovered()) {
                            if (!eb_cell_flags_arr(i,j,k-1).isCovered() && !eb_cell_flags_arr(i,j,k-2).isCovered() && !eb_cell_flags_arr(i,j,k-3).isCovered()) {
                                press_grad_z_arr(i,j,k) = dxInv[2] * ( scalar_view_arr(i,j,k-3) - three*scalar_view_arr(i,j,k-2) + two*scalar_view_arr(i,j,k-1) );
                            } else {
                                press_grad_z_arr(i,j,k) = dxInv[2] * ( scalar_view_arr(i,j,k-1) - scalar_view_arr(i,j,k-2) );
                            }
                        } else if (eb_cell_flags_arr(i,j,k-1).isCovered()) {
                            if (!eb_cell_flags_arr(i,j,k).isCovered() && !eb_cell_flags_arr(i,j,k+1).isCovered() && !eb_cell_flags_arr(i,j,k+2).isCovered()) {
                                press_grad_z_arr(i,j,k) = dxInv[2] * ( three*scalar_view_arr(i,j,k+1) - scalar_view_arr(i,j,k+2) - two*scalar_view_arr(i,j,k) );
                            } else {
                                press_grad_z_arr(i,j,k) = dxInv[2] * ( scalar_view_arr(i,j,k+1) - scalar_view_arr(i,j,k) );
                            }
                        } else {
                            press_grad_z_arr(i,j,k) = dxInv[2] * ( scalar_view_arr(i,j,k)-scalar_view_arr(i,j,k-1) );
                        }
                    } else {
                        press_grad_z_arr(i,j,k) = zero;
                    }
                });

            }

        }

    }
}

void
compute_pressure_gradient_hse (const MultiFab& p,
                   const MultiFab& density_pert,
                   const Geometry& geom,
                   const MultiFab& z_phys_center,
                   Vector<std::unique_ptr<MultiFab>>& mapfac,
                   Vector<MultiFab>& pressure_grad,
                   const SolverSettings& solveConfig)
{
    const bool uses_fitted_terrain = (solveConfig.grid_kind != MeshType::UniformSpacing);

    const Real body_accel = solveConfig.gravity;

    const Box domain = geom.Domain();
    const int domain_klo = domain.smallEnd(2);
    const int domain_khi = domain.bigEnd(2);

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(p,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);

        const Array4<const Real>& center_height_arr = z_phys_center.const_array(mfi);

        const Array4<const Real>& scalar_view_arr  = p.const_array(mfi);
        const Array4<const Real>& density_pert_arr = density_pert.const_array(mfi);

        const Array4<      Real>& pressure_grad_x_arr = pressure_grad[PressureGradIds::gpx].array(mfi);
        const Array4<      Real>& pressure_grad_y_arr = pressure_grad[PressureGradIds::gpy].array(mfi);

        const Array4<const Real>& map_factor_x_arr = mapfac[MapFactorField::u_x]->const_array(mfi);
        const Array4<const Real>& map_factor_y_arr = mapfac[MapFactorField::v_y]->const_array(mfi);

        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Real gpx = dxInv[0] * (scalar_view_arr(i,j,k) - scalar_view_arr(i-1,j,k));

            if (uses_fitted_terrain) {
                Real metric_xi = (center_height_arr(i,j,k) - center_height_arr(i-1,j,k)) * dxInv[0];
                Real dz_int   = half_value * (center_height_arr(i,j,k) - center_height_arr(i-1,j,k));

                Real dens_pert_top = density_pert_arr(i  ,j,k) - half_value * dz_int * vertical_gradient_cc(i  ,j,k,domain_klo,domain_khi,density_pert_arr,center_height_arr);
                Real dens_pert_bot = density_pert_arr(i-1,j,k) + half_value * dz_int * vertical_gradient_cc(i-1,j,k,domain_klo,domain_khi,density_pert_arr,center_height_arr);

                Real balance_force_hi = body_accel * dens_pert_top - hydrostatic_imbalance_cc(i  ,j,k,domain_klo,domain_khi,body_accel,scalar_view_arr,density_pert_arr,center_height_arr);
                Real balance_force_lo = body_accel * dens_pert_bot - hydrostatic_imbalance_cc(i-1,j,k,domain_klo,domain_khi,body_accel,scalar_view_arr,density_pert_arr,center_height_arr);

                gpx += metric_xi * half_value * (balance_force_hi + balance_force_lo);
            }
            pressure_grad_x_arr(i,j,k) = gpx;

            pressure_grad_x_arr(i,j,k) *= map_factor_x_arr(i,j,0);
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Real gpy = dxInv[1] * (scalar_view_arr(i,j,k) - scalar_view_arr(i,j-1,k));

            if (uses_fitted_terrain) {
                Real metric_eta = (center_height_arr(i,j,k) - center_height_arr(i,j-1,k)) * dxInv[1];
                Real dz_int    = half_value * (center_height_arr(i,j,k) - center_height_arr(i,j-1,k));

                Real dens_pert_top = density_pert_arr(i,j  ,k) - half_value * dz_int * vertical_gradient_cc(i,j  ,k,domain_klo,domain_khi,density_pert_arr,center_height_arr);
                Real dens_pert_bot = density_pert_arr(i,j-1,k) + half_value * dz_int * vertical_gradient_cc(i,j-1,k,domain_klo,domain_khi,density_pert_arr,center_height_arr);

                Real balance_force_hi = body_accel * dens_pert_top - hydrostatic_imbalance_cc(i,j  ,k,domain_klo,domain_khi,body_accel,scalar_view_arr,density_pert_arr,center_height_arr);
                Real balance_force_lo = body_accel * dens_pert_bot - hydrostatic_imbalance_cc(i,j-1,k,domain_klo,domain_khi,body_accel,scalar_view_arr,density_pert_arr,center_height_arr);

                gpy += metric_eta * half_value * (balance_force_hi + balance_force_lo);
            }
            pressure_grad_y_arr(i,j,k) = gpy;

            pressure_grad_y_arr(i,j,k) *= map_factor_y_arr(i,j,0);
        });
    }
}
