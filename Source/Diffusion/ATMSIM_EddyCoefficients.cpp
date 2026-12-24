
#include "ATMSIM_ImmersedWallCell.H"
#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_Constants.H"
#include "AtmSim_EddyViscosity.H"
#include "ATMSIM_LogShear.H"
#include "AtmSim_RANSClosure.H"
#include "ATMSIM_LongTailMixing.H"
#include "AtmSim_CanopyTurbulence.H"
#include "AtmSim_Diffusion.H"
#include "ATMSIM_PBLModels.H"
#include "ATMSIM_HorizontalTiles.H"
#include "ATMSIM_TerrainGeometry.H"
#include "AtmSim_LengthScaleCellSize.H"
#include "ATMSIM_TerrainRateBounds.H"
#include "AtmSim_MoistUtils.H"
#include "ATMSIM_RichardsonNumber.H"

using namespace amrex;

void ComputeMixingCoeffLES (Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                                   const MultiFab& state_working, MultiFab& mixCoeffMf,
                                   MultiFab& TkeSinkMF,
                                   const Geometry& geom, bool on_fitted_terrain,
                                   Vector<std::unique_ptr<MultiFab>>& mapfac,
                                   const std::unique_ptr<MultiFab>& z_phys_nd,
                                   const TurbulenceConfig& turbSettings, const Real gravity_strength,
                                   std::unique_ptr<SurfaceBoundary>&  ,
                                   const MoistureSlots& humid_indices,
                                   const MultiFab* xvel,
                                   const MultiFab* yvel)
{
    const GpuArray<Real, AMREX_SPACEDIM> reciprocalSpacing = geom.InvCellSizeArray();
    const GpuArray<Real, AMREX_SPACEDIM> gridInvSpacing = GridInvSpacing(geom);
    const Box& domain = geom.Domain();

    Real inv_turb_prandtl    = turbSettings.turb_prandtl_num_inv;
    Real inv_turb_schmidt    = turbSettings.turb_schmidt_num_inv;
    Real inv_tke_prandtl = one / turbSettings.tke_schmidt_num;

    bool use_virt_pot_grad = (turbSettings.buoyancy_temp_kind == BuoyancyTempKind::virt_pot_temp);
    bool use_liq_pot_grad = (turbSettings.buoyancy_temp_kind == BuoyancyTempKind::liq_pot_temp);

    bool isotropic = turbSettings.isotropic_mixing;

    if (turbSettings.large_eddy_model == SubgridType::StrainEddy)
    {
        Real Cs = turbSettings.Cs;
        bool planar_smag = turbSettings.planar_smag;

        bool l_slope_limit_on = planar_smag && turbSettings.planar_smag_slope_limiter && on_fitted_terrain;
        Real l_horiz_nu_cap   = (planar_smag) ? turbSettings.planar_smag_kh_cap : zero;
        bool l_terrain_limit_on = l_slope_limit_on || (l_horiz_nu_cap > zero);

        Real l_grav_mag = gravity_strength;
        Real l_stability_crit = turbSettings.critical_richardson;
        bool l_use_stability_corr = turbSettings.use_richardson_correction;
        bool l_xvel_avail = (xvel != nullptr);
        bool l_yvel_avail = (yvel != nullptr);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(mixCoeffMf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box bx_zone  = mfi.growntilebox(1) & domain;
            const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);
            const Array4<Real const >& cell_values = state_working.array(mfi);
            const StressTensorViews tau = stress_tensor_arrays(Stress_lev, mfi);
            const Array4<Real const> stress_xx = tau.stress_xx, stress_yy = tau.stress_yy, stress_zz = tau.stress_zz;
            const Array4<Real const> shear_stress_12 = tau.shear_stress_12, stress13_mf = tau.stress13_mf, stress23_mf = tau.stress23_mf;
            Array4<Real const> mf_scale_x = mapfac[MapFactorField::m_x]->const_array(mfi);
            Array4<Real const> mf_scale_y = mapfac[MapFactorField::m_y]->const_array(mfi);
            Array4<Real const> z_node_arr = z_phys_nd->const_array(mfi);

            Array4<Real const> u_comp_view = (l_xvel_avail) ? xvel->const_array(mfi) : Array4<Real const>{};
            Array4<Real const> v_comp_view = (l_yvel_avail) ? yvel->const_array(mfi) : Array4<Real const>{};

            ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real StrainRateSq;
                if (planar_smag) {
                    StrainRateSq = ComputeStrainRateSq2D(i,j,k,stress_xx,stress_yy,shear_stress_12);
                } else {
                    StrainRateSq = ComputeStrainRateSq(i,j,k,stress_xx,stress_yy,stress_zz,shear_stress_12,stress13_mf,stress23_mf);
                }
                Real strain_rate_mag = std::sqrt(two * StrainRateSq);

                Real dxInv = gridInvSpacing[0];
                Real invSpacingY = gridInvSpacing[1];
                Real invSpacingZ = reciprocalSpacing[2];
                if (on_fitted_terrain) {
                    invSpacingZ /= Evaluate_Metric_zeta_AtCellCenter(i,j,k, reciprocalSpacing, z_node_arr);
                }

                Real FilterWidth;
                Real FilterWidthH;
                if (isotropic) {
                    Real cellVolumeMapped = one / (dxInv * mf_scale_x(i,j,0) * invSpacingY * mf_scale_y(i,j,0) * invSpacingZ);
                    FilterWidth = std::cbrt(cellVolumeMapped);
                    FilterWidthH = FilterWidth;
                } else {
                    FilterWidth = one / invSpacingZ;
                    FilterWidthH = std::sqrt(one / (dxInv * mf_scale_x(i,j,0) * invSpacingY * mf_scale_y(i,j,0)));
                }

                Real rho = cell_values(i, j, k, ConsDensity_comp);
                Real SmagWidthSq_h = Cs * Cs * FilterWidthH * FilterWidthH;
                Real SmagWidthSq_v = Cs * Cs * FilterWidth * FilterWidth;

                Real base_visc_h = SmagWidthSq_h * strain_rate_mag;
                Real base_visc_v = SmagWidthSq_v * strain_rate_mag;

                if (l_terrain_limit_on) {
                    Real alpha = one;
                    if (l_slope_limit_on) {
                        alpha = SlopeLimitFactor(ComputeTerrainCellDiffs(i,j,k,z_node_arr));
                    }
                    base_visc_h = TerrainLimitedViscosity(base_visc_h, strain_rate_mag,
                                                            FilterWidthH, alpha, l_horiz_nu_cap, l_slope_limit_on);
                }

                Real stability_scale = one;

                if (l_use_stability_corr && l_xvel_avail && l_yvel_avail) {
                    Real N2 = ComputeBuoyFreq(i, j, k, invSpacingZ, l_grav_mag, cell_values, humid_indices);
                    Real Vert_shear_sq = ComputeVertShearSq(i, j, k, invSpacingZ, u_comp_view, v_comp_view);
                    Real Ri = ComputeStabilityRatio(N2, Vert_shear_sq);
                    stability_scale = StabilityDamping(Ri, l_stability_crit);
                }

                if (isotropic) {
                    visc_turb(i, j, k, EddyCoeffIds::Viscosity_h) = rho * base_visc_h * stability_scale;
                    visc_turb(i, j, k, EddyCoeffIds::Viscosity_v) = rho * base_visc_v * stability_scale;
                } else {
                    visc_turb(i, j, k, EddyCoeffIds::Viscosity_h) = rho * base_visc_h;
                    visc_turb(i, j, k, EddyCoeffIds::Viscosity_v) = rho * base_visc_v * stability_scale;
                }
            });
        }
    }
    else if (turbSettings.large_eddy_model == SubgridType::SubgridTke)
    {
        const Real l_tke_const        = turbSettings.Ck;
        const Real l_sink_const        = turbSettings.Ce;
        const Real l_sink_wall_const   = turbSettings.wall_dissipation_coeff;
        const Real Sink_len_coeff    = amrex::max(amrex::Real(zero), l_sink_const - Real(1.9)*l_tke_const);
        const Real l_grav_mag      = gravity_strength;

        const bool use_ref_potential = (turbSettings.theta_ref_scale > 0);
        const Real inv_potential_ref = one / amrex::max(turbSettings.theta_ref_scale, std::numeric_limits<Real>::min());
        const Real l_inv_potential0  = (use_ref_potential) ? inv_potential_ref : one;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mixCoeffMf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box bx_zone  = mfi.tilebox();

            const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);
            const Array4<Real>& tke_sink    = TkeSinkMF.array(mfi);

            const Array4<Real const > &cell_values = state_working.array(mfi);

            Array4<Real const> mf_scale_x = mapfac[MapFactorField::m_x]->const_array(mfi);
            Array4<Real const> mf_scale_y = mapfac[MapFactorField::m_y]->const_array(mfi);

            Array4<Real const> z_node_arr = z_phys_nd->const_array(mfi);

            ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real dxInv = gridInvSpacing[0];
                Real invSpacingY = gridInvSpacing[1];
                Real invSpacingZ = reciprocalSpacing[2];
                if (on_fitted_terrain) {
                    invSpacingZ /= Evaluate_Metric_zeta_AtCellCenter(i,j,k, reciprocalSpacing, z_node_arr);
                }
                Real FilterWidth;
                if (isotropic) {
                    Real cellVolumeMapped = one / (dxInv * mf_scale_x(i,j,0) * invSpacingY * mf_scale_y(i,j,0) * invSpacingZ);
                    FilterWidth = std::cbrt(cellVolumeMapped);
                } else {
                    FilterWidth = one / invSpacingZ;
                }

                Real theta_grad_z;
                if (use_virt_pot_grad) {
                    theta_grad_z = half_value * ( CellVirtualTheta(i, j, k+1, cell_values, humid_indices)
                                          -CellVirtualTheta(i, j, k-1, cell_values, humid_indices) )*invSpacingZ;
                } else if (use_liq_pot_grad) {
                    theta_grad_z = half_value * ( GetLiquidWaterPotTemp(i, j, k+1, cell_values, humid_indices)
                                          -GetLiquidWaterPotTemp(i, j, k-1, cell_values, humid_indices) )*invSpacingZ;
                } else {
                    theta_grad_z = half_value * ( cell_values(i, j, k+1, RhoPotTemp_comp) / cell_values(i, j, k+1, ConsDensity_comp)
                                          -cell_values(i, j, k-1, RhoPotTemp_comp) / cell_values(i, j, k-1, ConsDensity_comp) )*invSpacingZ;
                }

                Real E              = amrex::max(cell_values(i,j,k,RhoTurbEnergy_comp)/cell_values(i,j,k,ConsDensity_comp),Real(0.0));
                Real strat_param = l_grav_mag * theta_grad_z * l_inv_potential0;
                if (!use_ref_potential) {
                    strat_param *= cell_values(i,j,k,ConsDensity_comp) /
                                      cell_values(i,j,k,RhoPotTemp_comp);
                }

                Real length;
                Real eps       = std::numeric_limits<Real>::epsilon();
                if (strat_param <= eps) {
                    length = FilterWidth;
                } else {
                    length = Real(0.76) * std::sqrt(E / amrex::max(strat_param,eps));
                    length = amrex::min(length, FilterWidth);
                    length = amrex::max(length, Real(0.001) * FilterWidth);
                }

                Real FilterWidthH = (isotropic) ? length : std::sqrt(one / (dxInv * mf_scale_x(i,j,0) * invSpacingY * mf_scale_y(i,j,0)));

                Real ThetaMix_inv_v = (one + two*length/FilterWidth);
                Real ThetaMix_inv_h  = (isotropic) ? ThetaMix_inv_v : inv_turb_prandtl;

                visc_turb(i,j,k,EddyCoeffIds::Viscosity_h) = cell_values(i,j,k,ConsDensity_comp) * l_tke_const * FilterWidthH * std::sqrt(E);
                visc_turb(i,j,k,EddyCoeffIds::Viscosity_v) = cell_values(i,j,k,ConsDensity_comp) * l_tke_const * length * std::sqrt(E);
                visc_turb(i,j,k,EddyCoeffIds::PotTemp_h) = ThetaMix_inv_h * visc_turb(i,j,k,EddyCoeffIds::Viscosity_h);
                visc_turb(i,j,k,EddyCoeffIds::PotTemp_v) = ThetaMix_inv_v * visc_turb(i,j,k,EddyCoeffIds::Viscosity_v);
                visc_turb(i,j,k,EddyCoeffIds::MixingLength) = length;

                Real Ce;
                if ((l_sink_wall_const > 0) && (k==0)) {
                    Ce = l_sink_wall_const;
                } else {
                    Ce = Real(1.9)*l_tke_const + Sink_len_coeff*length / FilterWidth;
                }
                tke_sink(i,j,k) = cell_values(i,j,k,ConsDensity_comp) * Ce * std::pow(E,Real(1.5)) / length;
            });
        }
    }

    int ngc(1);
    Vector<Real> Factors = {inv_turb_prandtl, inv_tke_prandtl, inv_turb_schmidt, inv_turb_schmidt};
    Gpu::AsyncVector<Real> dev_mix_factors; dev_mix_factors.resize(Factors.size());
    Gpu::copy(Gpu::hostToDevice, Factors.begin(), Factors.end(), dev_mix_factors.begin());
    Real* mix_factor_ptr = dev_mix_factors.data();

    const bool use_tke_eq = ( turbSettings.large_eddy_model == SubgridType::SubgridTke );

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mixCoeffMf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx_zone   = mfi.tilebox();
        Box x_slab = bx_zone; x_slab.setSmall(0, 1); x_slab.setBig(0, ngc); x_slab.grow(1,1);
        Box y_slab = bx_zone; y_slab.setSmall(1, 1); y_slab.setBig(1, ngc); y_slab.grow(0,1);
        bx_zone = mfi.growntilebox(IntVect(ngc,ngc,0));

        const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);

        for (auto n = 1; n < EddyCoeffIds::Viscosity_v; ++n) {
            int offset = EddyCoeffIds::Viscosity_v;
            switch (n)
            {
             case EddyCoeffIds::TurbEnergy_h:
                if (use_tke_eq) {
                   ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                   {
                       int indx   = n;
                       int vert_idx = indx + offset;
                       visc_turb(i,j,k,indx)   = visc_turb(i,j,k,EddyCoeffIds::Viscosity_h) * mix_factor_ptr[indx-1];
                       visc_turb(i,j,k,vert_idx) = visc_turb(i,j,k,EddyCoeffIds::Viscosity_v) * mix_factor_ptr[indx-1];
                   });
                }
                break;
            default:
                ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    int indx   = n;
                    int vert_idx = indx + offset;

                    if (!(vert_idx == EddyCoeffIds::PotTemp_v && use_tke_eq)) {
                        visc_turb(i,j,k,indx)   = visc_turb(i,j,k,EddyCoeffIds::Viscosity_h) * mix_factor_ptr[indx-1];
                        visc_turb(i,j,k,vert_idx) = visc_turb(i,j,k,EddyCoeffIds::Viscosity_v) * mix_factor_ptr[indx-1];
                    }
                });
                break;
          }
       }
    }
}

void ComputeMixingCoeffLES_EB (Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                                   const MultiFab& state_working, MultiFab& mixCoeffMf,
                                   MultiFab& HeatFluxX, MultiFab& HeatFluxY, MultiFab& HeatFluxZ,
                                  const Geometry& geom,
                                  Vector<std::unique_ptr<MultiFab>>& mapfac,
                                  const TurbulenceConfig& turbSettings, const Real gravity_strength,
                                  [[maybe_unused]] const SolverSettings& solveConfig,
                                  std::unique_ptr<SurfaceBoundary>&  ,
                                  const MoistureSlots& humid_indices,
                                  const eb_& ebfact,
                                  const MultiFab* xvel,
                                  const MultiFab* yvel)
{
    const GpuArray<Real, AMREX_SPACEDIM> reciprocalSpacing = geom.InvCellSizeArray();
    const GpuArray<Real, AMREX_SPACEDIM> gridInvSpacing = GridInvSpacing(geom);
    Real dxInv = gridInvSpacing[0];
    Real invSpacingY = gridInvSpacing[1];
    Real invSpacingZ = reciprocalSpacing[2];

    const Box& domain = geom.Domain();

    Real inv_turb_prandtl    = turbSettings.turb_prandtl_num_inv;
    Real inv_turb_schmidt    = turbSettings.turb_schmidt_num_inv;
    Real inv_tke_prandtl = one / turbSettings.tke_schmidt_num;

    bool isotropic = turbSettings.isotropic_mixing;

    AMREX_ASSERT(turbSettings.large_eddy_model == SubgridType::StrainEddy);

    if (turbSettings.large_eddy_model == SubgridType::StrainEddy)
    {
        Real Cs = turbSettings.Cs;

        Real l_grav_mag = gravity_strength;
        Real l_stability_crit = turbSettings.critical_richardson;
        bool l_use_stability_corr = turbSettings.use_richardson_correction;
        bool l_xvel_avail = (xvel != nullptr);
        bool l_yvel_avail = (yvel != nullptr);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(mixCoeffMf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box bx_zone  = mfi.growntilebox(1) & domain;
            const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);
            const Array4<Real>& heat_flux_x_arr   = HeatFluxX.array(mfi);
            const Array4<Real>& heat_flux_y_arr   = HeatFluxY.array(mfi);
            const Array4<Real>& heat_flux_z_arr   = HeatFluxZ.array(mfi);
            const Array4<Real const >& cell_values = state_working.array(mfi);
            const StressTensorViews tau = stress_tensor_arrays(Stress_lev, mfi);
            const Array4<Real const> stress_xx = tau.stress_xx, stress_yy = tau.stress_yy, stress_zz = tau.stress_zz;
            const Array4<Real const> shear_stress_12 = tau.shear_stress_12, stress13_mf = tau.stress13_mf, stress23_mf = tau.stress23_mf;
            Array4<Real const> mf_scale_x = mapfac[MapFactorField::m_x]->const_array(mfi);
            Array4<Real const> mf_scale_y = mapfac[MapFactorField::m_y]->const_array(mfi);

            Array4<Real const> u_comp_view = (l_xvel_avail) ? xvel->const_array(mfi) : Array4<Real const>{};
            Array4<Real const> v_comp_view = (l_yvel_avail) ? yvel->const_array(mfi) : Array4<Real const>{};

            Array4<const EBCellFlag> center_flag_arr = (ebfact.get_readonly_eb_factory())->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> u_cell_flags = (ebfact.get_xface_factory())->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> v_cell_flags = (ebfact.get_yface_factory())->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> w_cell_flags = (ebfact.fetch_w_face_factory())->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const Real      > u_volume_fraction = (ebfact.get_xface_factory())->getVolFrac().const_array(mfi);
            Array4<const Real      > v_volume_fraction = (ebfact.get_yface_factory())->getVolFrac().const_array(mfi);

            ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (!center_flag_arr(i,j,k).isCovered()) {
                    Real StrainRateSq = zero;
                    if (center_flag_arr(i,j,k).isRegular()) {
                        StrainRateSq = ComputeStrainRateSq(i,j,k,stress_xx,stress_yy,stress_zz,shear_stress_12,stress13_mf,stress23_mf);
                    } else if (center_flag_arr(i,j,k).isSingleValued()) {
                        StrainRateSq = ComputeStrainRateSq_EB(i,j,k,stress_xx,stress_yy,stress_zz,shear_stress_12,stress13_mf,stress23_mf,center_flag_arr,u_cell_flags,v_cell_flags,w_cell_flags);
                    }
                    Real strain_rate_mag = std::sqrt(two * StrainRateSq);

                    Real FilterWidth;
                    Real FilterWidthH;
                    if (isotropic) {
                        Real cellVolumeMapped = one / (dxInv * mf_scale_x(i,j,0) * invSpacingY * mf_scale_y(i,j,0) * invSpacingZ);
                        FilterWidth = std::cbrt(cellVolumeMapped);
                        FilterWidthH = FilterWidth;
                    } else {
                        FilterWidth = one / invSpacingZ;
                        FilterWidthH = std::sqrt(one / (dxInv * mf_scale_x(i,j,0) * invSpacingY * mf_scale_y(i,j,0)));
                    }

                    Real rho = cell_values(i, j, k, ConsDensity_comp);
                    Real SmagWidthSq_h = Cs * Cs * FilterWidthH * FilterWidthH;
                    Real SmagWidthSq_v = Cs * Cs * FilterWidth * FilterWidth;

                    Real base_visc_h = SmagWidthSq_h * strain_rate_mag;
                    Real base_visc_v = SmagWidthSq_v * strain_rate_mag;

                    Real stability_scale = one;

                    if (l_use_stability_corr && l_xvel_avail && l_yvel_avail) {
                        Real N2 = zero;
                        Real Vert_shear_sq = zero;
                        bool shear_valid = false;
                        if (center_flag_arr(i,j,k).isRegular()) {
                            N2 = ComputeBuoyFreq(i, j, k, invSpacingZ, l_grav_mag, cell_values, humid_indices);
                            Vert_shear_sq = ComputeVertShearSq(i, j, k, invSpacingZ, u_comp_view, v_comp_view);
                            shear_valid = true;
                        } else if (center_flag_arr(i,j,k).isSingleValued()) {
                            N2 = ComputeBuoyFreq_EB(i, j, k, center_flag_arr, invSpacingZ, l_grav_mag, cell_values, humid_indices);
                            Vert_shear_sq = ComputeVertShearSq_EB(i, j, k, center_flag_arr, u_volume_fraction, v_volume_fraction, invSpacingZ, u_comp_view, v_comp_view, shear_valid);
                        }
                        if (shear_valid) {
                            Real Ri = ComputeStabilityRatio(N2, Vert_shear_sq);
                            stability_scale = StabilityDamping(Ri, l_stability_crit);
                        }
                    }

                    if (isotropic) {
                        visc_turb(i, j, k, EddyCoeffIds::Viscosity_h) = rho * base_visc_h * stability_scale;
                        visc_turb(i, j, k, EddyCoeffIds::Viscosity_v) = rho * base_visc_v * stability_scale;
                    } else {
                        visc_turb(i, j, k, EddyCoeffIds::Viscosity_h) = rho * base_visc_h;
                        visc_turb(i, j, k, EddyCoeffIds::Viscosity_v) = rho * base_visc_v * stability_scale;
                    }

                    Real theta_grad_z = zero;

                    if (center_flag_arr(i,j,k).isSingleValued() && center_flag_arr(i,j,k+1).isCovered()) {
                        amrex::Real pottemp    = cell_values(i, j, k,   RhoPotTemp_comp) / rho;
                        amrex::Real theta_below1 = cell_values(i,j,k-1,RhoPotTemp_comp)/cell_values(i,j,k-1,ConsDensity_comp);
                        amrex::Real theta_below2 = cell_values(i,j,k-2,RhoPotTemp_comp)/cell_values(i,j,k-2,ConsDensity_comp);
                        theta_grad_z = (three*pottemp - Real(4.)*theta_below1 + theta_below2) * half_value * invSpacingZ;
                    } else if (center_flag_arr(i,j,k).isSingleValued() && center_flag_arr(i,j,k-1).isCovered()) {
                        amrex::Real pottemp    = cell_values(i, j, k,   RhoPotTemp_comp) / rho;
                        amrex::Real theta_above1 = cell_values(i,j,k+1,RhoPotTemp_comp)/cell_values(i,j,k+1,ConsDensity_comp);
                        amrex::Real theta_above2 = cell_values(i,j,k+2,RhoPotTemp_comp)/cell_values(i,j,k+2,ConsDensity_comp);
                        theta_grad_z = (-theta_above2 + Real(4.)*theta_above1 - three*pottemp) * half_value * invSpacingZ;
                    } else if (!center_flag_arr(i,j,k).isCovered()) {
                        amrex::Real theta_below1 = cell_values(i,j,k-1,RhoPotTemp_comp)/cell_values(i,j,k-1,ConsDensity_comp);
                        amrex::Real theta_above1 = cell_values(i,j,k+1,RhoPotTemp_comp)/cell_values(i,j,k+1,ConsDensity_comp);
                        theta_grad_z = half_value * (theta_above1 - theta_below1) * invSpacingZ;
                    }

                    heat_flux_x_arr(i,j,k) = zero;
                    heat_flux_y_arr(i,j,k) = zero;
                    heat_flux_z_arr(i,j,k) = -inv_turb_prandtl * visc_turb(i,j,k,EddyCoeffIds::Viscosity_v) * theta_grad_z;

                } else {

                    heat_flux_x_arr(i,j,k) = zero;
                    heat_flux_y_arr(i,j,k) = zero;
                    heat_flux_z_arr(i,j,k) = zero;
                }
            });
        }
    }

    int ngc(1);
    Vector<Real> Factors = {inv_turb_prandtl, inv_tke_prandtl, inv_turb_schmidt, inv_turb_schmidt};
    Gpu::AsyncVector<Real> dev_mix_factors; dev_mix_factors.resize(Factors.size());
    Gpu::copy(Gpu::hostToDevice, Factors.begin(), Factors.end(), dev_mix_factors.begin());
    Real* mix_factor_ptr = dev_mix_factors.data();

    const bool use_tke_eq = ( turbSettings.large_eddy_model == SubgridType::SubgridTke );

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mixCoeffMf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx_zone   = mfi.tilebox();
        Box x_slab = bx_zone; x_slab.setSmall(0, 1); x_slab.setBig(0, ngc); x_slab.grow(1,1);
        Box y_slab = bx_zone; y_slab.setSmall(1, 1); y_slab.setBig(1, ngc); y_slab.grow(0,1);
        bx_zone = mfi.growntilebox(IntVect(ngc,ngc,0));

        const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);

        for (auto n = 1; n < EddyCoeffIds::Viscosity_v; ++n) {
            int offset = EddyCoeffIds::Viscosity_v;
            switch (n)
            {
             case EddyCoeffIds::TurbEnergy_h:
                if (use_tke_eq) {
                   ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                   {
                       int indx   = n;
                       int vert_idx = indx + offset;
                       visc_turb(i,j,k,indx)   = visc_turb(i,j,k,EddyCoeffIds::Viscosity_h) * mix_factor_ptr[indx-1];
                       visc_turb(i,j,k,vert_idx) = visc_turb(i,j,k,EddyCoeffIds::Viscosity_v) * mix_factor_ptr[indx-1];
                   });
                }
                break;
            default:
                ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    int indx   = n;
                    int vert_idx = indx + offset;

                    if (!(vert_idx == EddyCoeffIds::PotTemp_v && use_tke_eq)) {
                        visc_turb(i,j,k,indx)   = visc_turb(i,j,k,EddyCoeffIds::Viscosity_h) * mix_factor_ptr[indx-1];
                        visc_turb(i,j,k,vert_idx) = visc_turb(i,j,k,EddyCoeffIds::Viscosity_v) * mix_factor_ptr[indx-1];
                    }
                });
                break;
          }
       }
    }
}

namespace {
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real ib_volfrac_clipped (const Array4<Real const>& tb, int i, int j, int kk, int klo, int khi, Real small) noexcept
{
    const Real v = tb(i, j, amrex::min(amrex::max(kk, klo), khi));
    return (v < small) ? zero : v;
}
}

void ComputeMixingCoeffRANS (int level,
                                    Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                                    const MultiFab& state_working,
                                    const MultiFab& wall_dist,
                                    MultiFab& mixCoeffMf,
                                    MultiFab& TkeSinkMF,
                                    const Geometry& geom,
                                    bool on_fitted_terrain,
                                    const std::unique_ptr<MultiFab>& z_phys_nd,
                                    const TurbulenceConfig& turbSettings,
                                    const Real gravity_strength,
                                    std::unique_ptr<SurfaceBoundary>& FaceLayers,
                                    const MultiFab* z_0,
                                    const ForestTurbClosure& canopy_params,
                                    const MultiFab* canopy_drag_mf,
                                    const MultiFab* blank_frac_mf,
                                    bool flat_wall_tke_on,
                                    Real blank_frac_tol,
                                    Real blank_z0,
                                    const MultiFab* xvel,
                                    const MultiFab* yvel)
{
    const GpuArray<Real, AMREX_SPACEDIM> reciprocalSpacing = geom.InvCellSizeArray();
    const bool use_SurfaceModel = (FaceLayers != nullptr);

    const bool length_from_bl_depth = turbSettings.rans_length_from_pblh;
    if (length_from_bl_depth) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(use_SurfaceModel && FaceLayers->computes_bl_height(),
            "sim.rans_length_from_pblh needs zlo.type = sfc_layer and sim.most.pblh_calc = TWOHALF");
    }
    const MultiFab* bl_depth_mf = (length_from_bl_depth) ? FaceLayers->find_pbl_depth(level) : nullptr;

    Real inv_turb_prandtl    = turbSettings.turb_prandtl_num_inv;
    Real inv_turb_schmidt    = turbSettings.turb_schmidt_num_inv;
    Real inv_tke_prandtl = one / turbSettings.tke_schmidt_num;

    if (turbSettings.rans_model == ClosureType::tkeTransport)
    {
        const Real turb_visc_coeff_base       = turbSettings.turb_visc_coeff_base;
        const Real Turb_const_cubed  = turb_visc_coeff_base * turb_visc_coeff_base * turb_visc_coeff_base;
        const Real inv_len_const_sq  = one / (turbSettings.Cb * turbSettings.Cb);
        const Real turb_reynolds_crit    = turbSettings.turb_reynolds_crit;
        const Real turb_reynolds_min     = turbSettings.turb_reynolds_min;
        const Real rans_length_max    = turbSettings.rans_length_max;
        const Real l_length_floor      = turbSettings.rans_length_min;
        const Real grav_mag      = gravity_strength;
        const Real tke_lower_bound  = amrex::max(turbSettings.tke_lower_bound, std::numeric_limits<Real>::epsilon());

        const bool use_canopy_scale = canopy_params.enabled && (canopy_params.length_scale_factor > zero);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!use_canopy_scale || canopy_drag_mf,
            "sim.forest_canopy_tke needs the forest drag field");
        const Real canopy_length_coef = canopy_params.length_scale_factor;
        const Real Cr = turbSettings.rans_realize_limit;
        const bool use_nut_cap = (Cr > zero);
        const Real tail_length = turbSettings.rans_tail_length;
        const bool use_tail_mix = (tail_length > zero);
        const bool need_strain = use_nut_cap || use_tail_mix;
        const bool cap_logshear_on = need_strain && (turbSettings.rans_shear_scheme == ReynoldsShearStencil::log_profile);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!cap_logshear_on || (use_SurfaceModel && xvel && yvel),
            "sim.rans_shear_scheme = log_profile needs zlo.type = sfc_layer and the velocities of the shear_mag");
        const int domain_vert_lo = geom.Domain().smallEnd(2);
        const int domain_k_hi = geom.Domain().bigEnd(2);

        const bool use_ref_potential = (turbSettings.theta_ref_scale > 0);
        const Real inv_potential_ref = one / amrex::max(turbSettings.theta_ref_scale, std::numeric_limits<Real>::min());
        const Real inv_theta_base    = (use_ref_potential) ? inv_potential_ref : one;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mixCoeffMf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box bx_zone = mfi.tilebox();

            const Array4<Real const>& field_arr  = wall_dist.const_array(mfi);
            const Array4<Real const>& rough_arr = (use_SurfaceModel) ? z_0->const_array(mfi) : Array4<Real const>{};
            const Array4<Real const>& pbl_height_arr = (bl_depth_mf) ? bl_depth_mf->const_array(mfi) : Array4<Real const>{};
            const Array4<Real const>& canopy_drag_arr = (use_canopy_scale) ? canopy_drag_mf->const_array(mfi)
                                                                        : Array4<Real const>{};

            const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);
            const Array4<Real>& tke_sink    = TkeSinkMF.array(mfi);

            const Array4<Real const>& cell_values = state_working.array(mfi);

            const Array4<Real const>& z_node_arr = z_phys_nd->const_array(mfi);
            const Array4<Real const>& blank_frac_arr = (blank_frac_mf) ? blank_frac_mf->const_array(mfi) : Array4<Real const>{};
            const Real blank_frac_thresh = blank_frac_tol;

            const StressTensorViews tau = (need_strain) ? stress_tensor_arrays(Stress_lev, mfi) : StressTensorViews{};
            const Array4<Real const>& u_comp_view = (cap_logshear_on) ? xvel->const_array(mfi) : Array4<Real const>{};
            const Array4<Real const>& v_comp_view = (cap_logshear_on) ? yvel->const_array(mfi) : Array4<Real const>{};
            const log_law_fix::NearWallShearFields near_wall{u_comp_view, v_comp_view, tau.stress13_mf, tau.stress23_mf,
                                                             field_arr, z_node_arr};

            ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real eps = std::numeric_limits<Real>::epsilon();
                Real tke = amrex::max(cell_values(i,j,k,RhoTurbEnergy_comp)/cell_values(i,j,k,ConsDensity_comp), tke_lower_bound);

                Real invSpacingZ = reciprocalSpacing[2];
                if (on_fitted_terrain) {
                    invSpacingZ /= Evaluate_Metric_zeta_AtCellCenter(i,j,k, reciprocalSpacing, z_node_arr);
                }
                int km1 = k-1;
                if (blank_frac_arr) {
                    const Real b_m = ib_volfrac_clipped(blank_frac_arr, i, j, k-1, domain_vert_lo, domain_k_hi, blank_frac_thresh);
                    const Real b_0 = ib_volfrac_clipped(blank_frac_arr, i, j, k,   domain_vert_lo, domain_k_hi, blank_frac_thresh);
                    const Real b_p = ib_volfrac_clipped(blank_frac_arr, i, j, k+1, domain_vert_lo, domain_k_hi, blank_frac_thresh);
                    if (immersed_wall::is_transition_cell(blank_frac_thresh, b_m, b_0, b_p)) { km1 = k; }
                }
                Real theta_grad_z = half_value * ( cell_values(i,j,k+1,RhoPotTemp_comp)/cell_values(i,j,k+1,ConsDensity_comp)
                                          - cell_values(i,j,km1,RhoPotTemp_comp)/cell_values(i,j,km1,ConsDensity_comp) )*invSpacingZ;
                Real N2 = grav_mag * inv_theta_base * theta_grad_z;
                if (!use_ref_potential) {
                    N2 *= cell_values(i,j,k,ConsDensity_comp) /
                          cell_values(i,j,k,RhoPotTemp_comp);
                }

                Real l_g = (rough_arr) ? VON_KARMAN * (field_arr(i, j, k) + rough_arr(i, j, 0))
                         : (blank_frac_arr) ? VON_KARMAN * (field_arr(i, j, k) + blank_z0)
                                    : VON_KARMAN * field_arr(i, j, k);

                Real l_length_cap = rans_length_max;
                if (pbl_height_arr) {
                    l_length_cap = amrex::min(rans_length_max, amrex::max(l_length_floor, VON_KARMAN * Real(0.1) * pbl_height_arr(i,j,0)));
                }
                l_g = RANS_LENGTH_SCALE::harmonic_length(l_g, l_length_cap);

                Real length = RANS_LENGTH_SCALE::stratified_length(l_g, N2, tke, Turb_const_cubed, inv_len_const_sq, turb_reynolds_crit, turb_reynolds_min, eps);
                if (canopy_drag_arr) {
                    length = canopy_eddy::capped_length(length, canopy_drag_arr(i,j,k), canopy_length_coef);
                }
                visc_turb(i, j, k, EddyCoeffIds::MixingLength) = length;

                tke_sink(i, j, k) = RANS_LENGTH_SCALE::density_dissip_rate(cell_values(i, j, k, ConsDensity_comp), Turb_const_cubed, tke, length);

                if (flat_wall_tke_on && blank_frac_arr) {
                    const Real bk = blank_frac_arr(i,j,k);
                    if (bk >= blank_frac_thresh && bk < one - blank_frac_thresh) {
                        Real l_flat_length = (rough_arr) ? VON_KARMAN * (half_value / reciprocalSpacing[2] + rough_arr(i, j, 0))
                                               : VON_KARMAN * (half_value / reciprocalSpacing[2] + blank_z0);
                        l_flat_length = RANS_LENGTH_SCALE::harmonic_length(l_flat_length, l_length_cap);
                        const Real flat_length = RANS_LENGTH_SCALE::stratified_length(l_flat_length, N2, tke, Turb_const_cubed, inv_len_const_sq, turb_reynolds_crit, turb_reynolds_min, eps);
                        tke_sink(i, j, k) = RANS_LENGTH_SCALE::density_dissip_rate(cell_values(i, j, k, ConsDensity_comp), Turb_const_cubed, tke, flat_length);
                    }
                }

                Real Rt = RANS_LENGTH_SCALE::soft_clip_richardson(RANS_LENGTH_SCALE::richardson_from_length(length, N2, tke, Turb_const_cubed), turb_reynolds_crit, turb_reynolds_min);

                Real cmu       = RANS_LENGTH_SCALE::cmu(Rt, turb_visc_coeff_base);
                Real cmu_stability_ratio = RANS_LENGTH_SCALE::cmu_stability_ratio(Rt, turb_visc_coeff_base);
                visc_turb(i, j, k, EddyCoeffIds::TurbReynolds)        = Rt;
                visc_turb(i, j, k, EddyCoeffIds::RANS_visc_coef)       = cmu;
                visc_turb(i, j, k, EddyCoeffIds::EddyViscCoeffPrime) = cmu_stability_ratio;

                Real nut = cmu * std::sqrt(tke) * length;

                Real S = zero;
                if (need_strain) {
                    Real StrainRateSq = ComputeStrainRateSq(i,j,k,tau.stress_xx,tau.stress_yy,tau.stress_zz,tau.shear_stress_12,tau.stress13_mf,tau.stress23_mf);
                    if (cap_logshear_on && k > domain_vert_lo && k < domain_k_hi) {
                        StrainRateSq = log_law_fix::log_corrected_strain_rate_sq(i, j, k, StrainRateSq, near_wall, rough_arr(i,j,0));
                    }
                    S = std::sqrt(two * StrainRateSq);
                }
                Real visc_cap_ratio = zero;
                if (use_nut_cap) {
                    nut = RANS_LENGTH_SCALE::realizable_eddy_visc(nut, tke, S, Cr, visc_cap_ratio);
                }
                visc_turb(i, j, k, EddyCoeffIds::ViscLimitRatio) = visc_cap_ratio;

                Real thermal_visc = cmu_stability_ratio / cmu * nut;

                if (use_tail_mix) {
                    const tail_mixing::MixingCoeffs K =
                        tail_mixing::tail_mix_coeffs(tail_length, VON_KARMAN, field_arr(i, j, k), N2, S);
                    nut       = amrex::max(nut, K.Km);
                    thermal_visc = amrex::max(thermal_visc, K.Kh);
                    visc_turb(i, j, k, EddyCoeffIds::RANS_BUOY_FREQ_SQ) = N2;
                    visc_turb(i, j, k, EddyCoeffIds::ShearRate) = S;
                } else {
                    visc_turb(i, j, k, EddyCoeffIds::RANS_BUOY_FREQ_SQ) = zero;
                    visc_turb(i, j, k, EddyCoeffIds::ShearRate) = zero;
                }
                visc_turb(i, j, k, EddyCoeffIds::Viscosity_h) = cell_values(i, j, k, ConsDensity_comp) * nut;
                visc_turb(i, j, k, EddyCoeffIds::Viscosity_v) = visc_turb(i, j, k, EddyCoeffIds::Viscosity_h);
                visc_turb(i, j, k, EddyCoeffIds::PotTemp_v) = cell_values(i, j, k, ConsDensity_comp) * thermal_visc;
            });
        }
    }

    Vector<Real> Factors = {inv_turb_prandtl, inv_tke_prandtl, inv_turb_schmidt, inv_turb_schmidt};
    Gpu::AsyncVector<Real> dev_mix_factors; dev_mix_factors.resize(Factors.size());
    Gpu::copy(Gpu::hostToDevice, Factors.begin(), Factors.end(), dev_mix_factors.begin());
    Real* mix_factor_ptr = dev_mix_factors.data();

    const bool use_tke_eq = ( turbSettings.rans_model == ClosureType::tkeTransport );
    const bool consistent = use_tke_eq && turbSettings.rans_matched_diffusivity;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mixCoeffMf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx_zone = mfi.tilebox();

        const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);

        for (auto n = 1; n < EddyCoeffIds::Viscosity_v; ++n) {
            int offset = EddyCoeffIds::Viscosity_v;
            switch (n)
            {
             case EddyCoeffIds::TurbEnergy_h:
                if (use_tke_eq) {
                   ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                   {
                       int indx   = n;
                       int vert_idx = indx + offset;
                       visc_turb(i,j,k,indx)   = visc_turb(i,j,k,EddyCoeffIds::Viscosity_h) * mix_factor_ptr[indx-1];
                       visc_turb(i,j,k,vert_idx) = visc_turb(i,j,k,indx);
                   });
                }
                break;
            default:
                ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    int indx   = n;
                    int vert_idx = indx + offset;

                    if (consistent) {
                        visc_turb(i,j,k,indx) = visc_turb(i,j,k,EddyCoeffIds::PotTemp_v);
                        if (vert_idx != EddyCoeffIds::PotTemp_v) {
                            visc_turb(i,j,k,vert_idx) = visc_turb(i,j,k,EddyCoeffIds::PotTemp_v);
                        }
                    } else {
                        visc_turb(i,j,k,indx)   = visc_turb(i,j,k,EddyCoeffIds::Viscosity_h) * mix_factor_ptr[indx-1];

                        if (!(vert_idx == EddyCoeffIds::PotTemp_v && use_tke_eq)) {
                            visc_turb(i,j,k,vert_idx) = visc_turb(i,j,k,indx);
                        }
                    }
                });
                break;
          }
       }
    }
}

void ComputeMixingCoeff (double dt,
                                const MultiFab& xvel, const MultiFab& yvel,
                                Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                                MultiFab& state_working,
                                const MultiFab& wall_dist,
                                MultiFab& mixCoeffMf,
                                MultiFab& HeatFluxX, MultiFab& HeatFluxY, MultiFab& HeatFluxZ, MultiFab& TkeSinkMF,
                                const Geometry& geom,
                                Vector<std::unique_ptr<MultiFab>>& mapfac,
                                const std::unique_ptr<MultiFab>& z_phys_nd,
                                const std::unique_ptr<MultiFab>& z_surface_node,
                                const std::unique_ptr<MultiFab>& z_phys_center,
                                const SolverSettings& solveConfig,
                                std::unique_ptr<SurfaceBoundary>& FaceLayers,
                                const MultiFab* z_0,
                                const bool& on_fitted_terrain,
                                const bool& moisture_active,
                                int level,
                                const BCRec* edge_rec_ptr,
                                const eb_& ebfact,
                                bool vertical_only,
                                const MultiFab* heat_rate_mf,
                                const MultiFab* terrain_mask_mf,
                                const MultiFab* canopy_drag_mf,
                                const MultiFab* Fire_heat_atm,
                                twohalf_edmf::PblStateStore* edmf_level_states)
{
    BL_PROFILE_VAR("ComputeMixingCoeff()",ComputeMixingCoeff);

    TurbulenceConfig turbSettings = solveConfig.turbSettings[level];
    const Real gravity_strength = solveConfig.gravity;

    if (!FaceLayers) {
        AMREX_ALWAYS_ASSERT(!vertical_only);
    }

    bool apply_phys_bcs = true;

    if (turbSettings.large_eddy_model != SubgridType::None) {
        if (solveConfig.terrain_mode == TerrainKind::EB) {
            ComputeMixingCoeffLES_EB(Stress_lev,
                                        state_working, mixCoeffMf,
                                        HeatFluxX, HeatFluxY, HeatFluxZ,
                                        geom,
                                        mapfac, turbSettings, gravity_strength,
                                        solveConfig,
                                        FaceLayers, solveConfig.humid_indices,
                                        ebfact, &xvel, &yvel);
        } else {
            ComputeMixingCoeffLES(Stress_lev,
                                        state_working, mixCoeffMf,
                                        TkeSinkMF,
                                        geom, on_fitted_terrain,
                                        mapfac, z_phys_nd, turbSettings, gravity_strength,
                                        FaceLayers, solveConfig.humid_indices,
                                        &xvel, &yvel);
        }
    }

    if (turbSettings.rans_model != ClosureType::None) {
        ComputeMixingCoeffRANS(level, Stress_lev, state_working, wall_dist,
                                      mixCoeffMf,
                                      TkeSinkMF,
                                      geom, on_fitted_terrain,
                                      z_phys_nd, turbSettings, gravity_strength,
                                      FaceLayers, z_0,
                                      solveConfig.canopyMixing, canopy_drag_mf,
                                      (solveConfig.immersed_fraction_stress) ? terrain_mask_mf : nullptr,
                                      solveConfig.immersed_flat_wall_dissipation,
                                      solveConfig.immersed_small_volfrac,
                                      solveConfig.immersed_z0,
                                      &xvel, &yvel);
    }

    if (turbSettings.pbl_scheme == LayerScheme::MYJ) {
        ComputeDiffusivityTkeLocal(dt, xvel, yvel, state_working, mixCoeffMf,
                              geom, turbSettings, FaceLayers,
                              on_fitted_terrain, moisture_active,
                              level, edge_rec_ptr, vertical_only, z_phys_nd, z_surface_node, z_phys_center,
                              solveConfig.humid_indices);
    } else if (turbSettings.pbl_scheme == LayerScheme::TWOHALF) {
        ComputeDiffusivityTkeStabFn(xvel, yvel, state_working, mixCoeffMf,
                                 geom, turbSettings, FaceLayers,
                                 on_fitted_terrain, moisture_active,
                                 level, edge_rec_ptr, vertical_only, z_phys_nd, z_surface_node, z_phys_center,
                                 solveConfig.humid_indices);
    } else if (turbSettings.pbl_scheme == LayerScheme::TWOHALF_EDMF) {
        ComputeDiffusivityTkeMassFlux(dt, xvel, yvel, state_working, mixCoeffMf,
                                   geom, turbSettings, FaceLayers,
                                   on_fitted_terrain, moisture_active,
                                   level, edge_rec_ptr, vertical_only, z_phys_nd, z_surface_node, z_phys_center,
                                   solveConfig.humid_indices, heat_rate_mf, edmf_level_states);
    } else if (turbSettings.pbl_scheme == LayerScheme::MRF) {
        ComputeDiffusivityKProfile(xvel, yvel, state_working, mixCoeffMf,
                              geom, turbSettings, FaceLayers,
                              on_fitted_terrain, moisture_active,
                              level, edge_rec_ptr, vertical_only, z_phys_nd, z_surface_node, z_phys_center,
                              solveConfig.humid_indices, terrain_mask_mf, Fire_heat_atm,
                              {{mapfac[MapFactorField::m_x].get(), mapfac[MapFactorField::m_y].get()}});
    } else if (turbSettings.pbl_scheme == LayerScheme::YSU) {
        ComputeDiffusivityNonlocalK(xvel, yvel, state_working, mixCoeffMf,
                              geom, turbSettings, FaceLayers,
                              on_fitted_terrain, moisture_active,
                              level, edge_rec_ptr, vertical_only, z_phys_nd, z_surface_node, z_phys_center,
                              solveConfig.humid_indices,
                              heat_rate_mf, terrain_mask_mf,
                              {{mapfac[MapFactorField::m_x].get(), mapfac[MapFactorField::m_y].get()}});
    } else if (turbSettings.uses_tke_family()) {
    } else if (turbSettings.pbl_scheme != LayerScheme::None) {
        Abort("ComputeMixingCoeff: no PBL soil_vapor_diffusivity for sim.pbl_scheme = " +
              std::string(amrex::getEnumNameString(turbSettings.pbl_scheme)));
    }

    {
        int mask_covered    = 0;
        int mask_uncovered = 1;
        int mask_phys_bdy    = 2;
        int is_interior   = 3;
        iMultiFab cc_mask(mixCoeffMf.boxArray(),mixCoeffMf.DistributionMap(),1,1);
        cc_mask.BuildMask(geom.Domain(), geom.periodicity(), mask_covered, mask_uncovered, mask_phys_bdy, is_interior);

        Box domain = geom.Domain();
        for (int i = 0; i < AMREX_SPACEDIM; ++i) {
            if (geom.isPeriodic(i)) {
                domain.grow(i,1);
            }
        }

        mixCoeffMf.FillBoundary(geom.periodicity());

        int ncomp  = mixCoeffMf.nComp();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(mixCoeffMf); mfi.isValid(); ++mfi)
        {
            Box vbx = mfi.validbox();

            Box x_lo_slab = mfi.growntilebox(1); x_lo_slab.setBig(0, vbx.smallEnd(0)-1);
            Box y_lo_slab = mfi.growntilebox(1); y_lo_slab.setBig(1, vbx.smallEnd(1)-1);
            Box z_lo_slab = mfi.growntilebox(1); z_lo_slab.setBig(2, vbx.smallEnd(2)-1);

            Box x_hi_slab = mfi.growntilebox(1); x_hi_slab.setSmall(0, vbx.bigEnd(0)+1);
            Box y_hi_slab = mfi.growntilebox(1); y_hi_slab.setSmall(1, vbx.bigEnd(1)+1);
            Box z_hi_slab = mfi.growntilebox(1); z_hi_slab.setSmall(2, vbx.bigEnd(2)+1);

            int i_lower   = vbx.smallEnd(0); int i_upper = vbx.bigEnd(0);
            int j_lower   = vbx.smallEnd(1); int j_upper = vbx.bigEnd(1);
            int zbox_lo   = vbx.smallEnd(2); int zbox_hi = vbx.bigEnd(2);

            const Array4<Real>& visc_turb = mixCoeffMf.array(mfi);
            const Array4<int>& mask_arr = cc_mask.array(mfi);

            auto domlo = lbound(domain);
            auto domhi = ubound(domain);

            ParallelFor(x_lo_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int lj = amrex::min(amrex::max(j, domlo.y), domhi.y);
                int lk = amrex::min(amrex::max(k, domlo.z), domhi.z);
                if ((mask_arr(i,j,k) == mask_uncovered && mask_arr(i_lower,lj,lk) != mask_uncovered) ||
                    (mask_arr(i,j,k) == mask_phys_bdy    && i < domlo.x && apply_phys_bcs)) {
                    for (int n = 0; n < ncomp; n++) {
                        visc_turb(i,j,k,n) = visc_turb(i_lower,lj,lk,n);
                    }
                }
            });
            ParallelFor(x_hi_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int lj = amrex::min(amrex::max(j, domlo.y), domhi.y);
                int lk = amrex::min(amrex::max(k, domlo.z), domhi.z);
                if ((mask_arr(i,j,k) == mask_uncovered && mask_arr(i_upper,lj,lk) != mask_uncovered) ||
                    (mask_arr(i,j,k) == mask_phys_bdy    && i > domhi.x && apply_phys_bcs)) {
                    for (int n = 0; n < ncomp; n++) {
                        visc_turb(i,j,k,n) = visc_turb(i_upper,lj,lk,n);
                    }
                }
            });
            ParallelFor(y_lo_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int lk = amrex::min(amrex::max(k, domlo.z), domhi.z);
                if ((mask_arr(i,j,k) == mask_uncovered && mask_arr(i,j_lower,lk) != mask_uncovered) ||
                    (mask_arr(i,j,k) == mask_phys_bdy    && j < domlo.y && apply_phys_bcs)) {
                    for (int n = 0; n < ncomp; n++) {
                        visc_turb(i,j,k,n) = visc_turb(i,j_lower,lk,n);
                    }
                }
            });
            ParallelFor(y_hi_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int lk = amrex::min(amrex::max(k, domlo.z), domhi.z);
                if ((mask_arr(i,j,k) == mask_uncovered && mask_arr(i,j_upper,lk) != mask_uncovered)||
                    (mask_arr(i,j,k) == mask_phys_bdy    && j > domhi.y && apply_phys_bcs)) {
                    for (int n = 0; n < ncomp; n++) {
                        visc_turb(i,j,k,n) = visc_turb(i,j_upper,lk,n);
                    }
                }
            });
            ParallelFor(z_lo_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if ((mask_arr(i,j,k) == mask_uncovered && mask_arr(i,j,zbox_lo) != mask_uncovered) ||
                    (mask_arr(i,j,k) == mask_phys_bdy    && k < domlo.z && apply_phys_bcs)) {
                    for (int n = 0; n < ncomp; n++) {
                        visc_turb(i,j,k,n) = visc_turb(i,j,zbox_lo,n);
                    }
                }
            });
            ParallelFor(z_hi_slab, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if ((mask_arr(i,j,k) == mask_uncovered && mask_arr(i,j,zbox_hi) != mask_uncovered) ||
                    (mask_arr(i,j,k) == mask_phys_bdy    && k > domhi.z && apply_phys_bcs)) {
                    for (int n = 0; n < ncomp; n++) {
                        visc_turb(i,j,k,n) = visc_turb(i,j,zbox_hi,n);
                    }
                }
            });
            ParallelFor(mfi.growntilebox(1), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (mask_arr(i,j,k) != mask_uncovered) { return; }

                int si = amrex::min(amrex::max(i, i_lower), i_upper);
                int sj = amrex::min(amrex::max(j, j_lower), j_upper);
                int sk = amrex::min(amrex::max(k, zbox_lo), zbox_hi);
                bool gx = (si != i);
                bool gy = (sj != j);
                bool gz = (sk != k);

                if (gx && mask_arr(si,j,k) != mask_uncovered) { return; }
                if (gy && mask_arr(i,sj,k) != mask_uncovered) { return; }
                if (gz && mask_arr(i,j,sk) != mask_uncovered) { return; }

                int ii = si; int jj = sj; int kk = sk;
                if        (gx && gy && mask_arr(si,sj,k ) != mask_uncovered) {
                    kk = k;
                } else if (gx && gz && mask_arr(si,j ,sk) != mask_uncovered) {
                    jj = j;
                } else if (gy && gz && mask_arr(i ,sj,sk) != mask_uncovered) {
                    ii = i;
                }
                for (int n = 0; n < ncomp; n++) {
                    visc_turb(i,j,k,n) = visc_turb(ii,jj,kk,n);
                }
            });
        }

        mixCoeffMf.FillBoundary(geom.periodicity());
    }
}
