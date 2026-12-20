#include <AMReX_MultiFab.H>
#include "AtmSim_Constants.H"
#include <AMReX_ArrayLim.H>
#include <AMReX_BCRec.H>
#include <AMReX_TableData.H>
#include <AMReX_GpuContainers.H>

#include <AtmSim_ImmersedForcing.H>
#include <AtmSim_NumericalDiffusion.H>
#include <AtmSim_PlaneAverage.H>
#include <ATMSIM_SourceTermHeaders.H>
#include <AtmSim_CanopyTurbulence.H>
#include <ATMSIM_Integrator_slow_headers.H>
#include <AtmSim_MOSTStress.H>

using namespace amrex;

namespace {

enum class SourceExtent { Column, Field };

void
add_user_scalar_source (const Box& bx,
                        const Array4<Real>& cell_increment,
                        const Array4<const Real>& cell_values,
                        const Array4<const Real>& source_view,
                        const int n,
                        const SourceExtent extent,
                        const bool forcing_on_primitive_vars)
{
    if (extent == SourceExtent::Field)
    {
        if (forcing_on_primitive_vars) {
            const int nr = ConsDensity_comp;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                cell_increment(i, j, k, n) += cell_values(i,j,k,nr) * source_view(i, j, k);
            });
        } else {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                cell_increment(i, j, k, n) += source_view(i, j, k);
            });
        }
    } else {
        if (forcing_on_primitive_vars) {
            const int nr = ConsDensity_comp;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                cell_increment(i, j, k, n) += cell_values(i,j,k,nr) * source_view(0, 0, k);
            });
        } else {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                cell_increment(i, j, k, n) += source_view(0, 0, k);
            });
        }
    }
}

}


void assemble_source_terms (int level,
                   int  ,
                   double dt,
                   double t_fill_now,
                   const Vector<MultiFab>& S_data,
                   const  MultiFab & primitive_state,
                          MultiFab & source,
                   const  MultiFab & background_state,
                   const  MultiFab*  z_phys_center,
                   const  MultiFab & xvel,
                   const  MultiFab & yvel,
                   const  MultiFab & zvel,
                   const MultiFab* heat_rate_mf,
                          MultiFab* terrain_mask_mf,
                   const Geometry geom,
                   const SolverSettings& solveConfig,
                   Vector<std::unique_ptr<MultiFab>>& mapfac,
                   const MultiFab* rhotheta_forcing,
                   const MultiFab* rhoqt_forcing,
                   const Real* dptr_zvel_base_sub,
                   const Vector<Real*> d_damp_target_ptrs_at_lev,
                   const Real* d_damp_weight_at_lev,
                   InflowFluctuation& turb_pert_obj,
                   const Table1D<Real> density_plane_avg,
                   const Table1D<Real> temp_horiz_mean,
                   const MultiFab* canopy_drag_mf,
                   const MultiFab* q_cell_prev,
                   bool is_slow_stage,
                   MultiFab* immersed_wall_heat_flux,
                   MultiFab* immersed_wall_tke_target,
                   MultiFab* immersed_wall_moisture_flux)
{
    BL_PROFILE_REGION("atmsim_make_sources()");

    Real time = static_cast<Real>(t_fill_now);

    if (is_slow_stage) {
        source.setVal(0.);
    } else {
        source.setVal(0.0,ConsDensity_comp,2);
    }

    const bool l_use_num_diffusion      = solveConfig.use_numeric_mixing;

    TurbulenceConfig tc = solveConfig.turbSettings[level];
    const bool tke_enabled  = tc.has_tke_field;
    const bool l_KE_diffusion = tc.tke_mixing_3d_enabled;

    const Box& domain = geom.Domain();

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();
    const GpuArray<Real, AMREX_SPACEDIM> dx    = geom.CellSizeArray();

    MultiFab hydrostatic_density (background_state, make_alias, ReferenceProfile::base_density_comp , 1);
    MultiFab th_hse_state (background_state, make_alias, ReferenceProfile::base_theta_comp , 1);
    MultiFab vap_hse_base (background_state, make_alias, ReferenceProfile::base_vapor_comp , 1);

    Real* theta_bar_rayl = d_damp_target_ptrs_at_lev[RelaxComp::theta_bar_rayl];

    bool use_fast_rayleigh_uvt = solveConfig.relax_fast_uvT(level);
    bool use_obstacle_fast = solveConfig.immersed_forcing_fast_active(level);

    bool vapor_on = (solveConfig.moist_physics_kind != MoistureScheme::None);

    const bool use_canopy_turbulence = is_slow_stage && solveConfig.canopyMixing.enabled;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!use_canopy_turbulence || (canopy_drag_mf && q_cell_prev),
        "sim.forest_canopy_tke needs the forest drag field and the old state in assemble_source_terms");

    Table1D<Real>      dptr_density_plane, dptr_theta_plane, dptr_vapor_mix_plane, dptr_cloud_mix_plane;
    Table1D<Real>      dptr_density_plane_if, dptr_theta_plane_if;
    TableData<Real, 1>  density_plane_tab,  theta_plane_tab,  vapor_mix_plane_tab,  cloud_mix_plane_tab;

    bool use_embedded_body_forcing = (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                                  solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);

    AMREX_ALWAYS_ASSERT(!use_embedded_body_forcing || (density_plane_avg && temp_horiz_mean));
    if (use_embedded_body_forcing && density_plane_avg && temp_horiz_mean) {
        dptr_density_plane_if = density_plane_avg;
        dptr_theta_plane_if = temp_horiz_mean;
    }

    bool do_plane_averages = (is_slow_stage && dptr_zvel_base_sub);

    if (do_plane_averages)
    {
        AMREX_ALWAYS_ASSERT(solveConfig.grid_kind != MeshType::VaryingSpacing);

        IntVect ng_c(S_data[InteriorVarIds::cons].nGrowVect()); ng_c[2] = 1;
        int ncomp = (!vapor_on) ? 2 : RhoMoist2_comp+1;
        MultiFab cons(S_data[InteriorVarIds::cons], make_alias, 0, ncomp);

        PlaneMeanReducer cons_plane_mean(&cons, geom, solveConfig.average_plane_axis, ng_c);
        cons_plane_mean.do_plane_averages(AxisZ(), cons_plane_mean.field());

        int ncell = cons_plane_mean.profile_cell_count();

        Gpu::HostVector<    Real> density_plane_h(ncell);
        Gpu::DeviceVector<  Real> density_plane_d(ncell);

        Gpu::HostVector<    Real> theta_plane_h(ncell);
        Gpu::DeviceVector<  Real> theta_plane_d(ncell);

        cons_plane_mean.mean_profile(ConsDensity_comp     , density_plane_h);
        cons_plane_mean.mean_profile(RhoPotTemp_comp, theta_plane_h);

        Gpu::copyAsync(Gpu::hostToDevice, density_plane_h.begin(), density_plane_h.end(), density_plane_d.begin());
        Gpu::copyAsync(Gpu::hostToDevice, theta_plane_h.begin(), theta_plane_h.end(), theta_plane_d.begin());

        Real* dptr_density = density_plane_d.data();
        Real* dptr_theta = theta_plane_d.data();

        Box padded_domain  = domain; padded_domain.grow(2,ng_c[2]);
        density_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});
        theta_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});

        int offset = ng_c[2];

        dptr_density_plane = density_plane_tab.table();
        dptr_theta_plane = theta_plane_tab.table();
        ParallelFor(ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
        {
            dptr_density_plane(k-offset) = dptr_density[k];
            dptr_theta_plane(k-offset) = dptr_theta[k];
        });

        if (vapor_on)
        {
            Gpu::HostVector<  Real> vapor_mix_plane_h(ncell), cloud_mix_plane_h(ncell);
            Gpu::DeviceVector<Real> vapor_mix_plane_d(ncell), cloud_mix_plane_d(ncell);

            cons_plane_mean.mean_profile(RhoMoist1_comp, vapor_mix_plane_h);
            Gpu::copyAsync(Gpu::hostToDevice, vapor_mix_plane_h.begin(), vapor_mix_plane_h.end(), vapor_mix_plane_d.begin());

            cons_plane_mean.mean_profile(RhoMoist2_comp, cloud_mix_plane_h);
            Gpu::copyAsync(Gpu::hostToDevice, cloud_mix_plane_h.begin(), cloud_mix_plane_h.end(), cloud_mix_plane_d.begin());

            Real* dptr_vapor_mix = vapor_mix_plane_d.data();
            Real* dptr_cloud_mix = cloud_mix_plane_d.data();

            vapor_mix_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});
            cloud_mix_plane_tab.resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});

            dptr_vapor_mix_plane = vapor_mix_plane_tab.table();
            dptr_cloud_mix_plane = cloud_mix_plane_tab.table();
            ParallelFor(ncell, [=] AMREX_GPU_DEVICE (int k) noexcept
            {
                dptr_vapor_mix_plane(k-offset) = dptr_vapor_mix[k];
                dptr_cloud_mix_plane(k-offset) = dptr_cloud_mix[k];
            });
        }
    }

    int klo = domain.smallEnd(2);
    int khi = domain.bigEnd(2);


#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
    for ( MFIter mfi(S_data[InteriorVarIds::cons],TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box bx  = mfi.tilebox();

        const Array4<const Real>& cell_values  = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<const Real>& cell_primitives  = primitive_state.array(mfi);
        const Array4<Real>      & cell_increment   = source.array(mfi);

        const Array4<const Real>& r0 = hydrostatic_density.const_array(mfi);
        const Array4<const Real>& th0 = th_hse_state.const_array(mfi);
        const Array4<const Real>& qv0 = vap_hse_base.const_array(mfi);

        const Array4<const Real>& center_height_arr = z_phys_center->const_array(mfi);

        const Array4<const Real>& blank_cell_arr = (terrain_mask_mf) ? terrain_mask_mf->const_array(mfi) :
                                                               Array4<const Real>{};



        if (solveConfig.radiation_type != RadiationKind::None &&
            is_slow_stage && heat_rate_mf != nullptr) {
            auto const& heating_rate_arr = heat_rate_mf->const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                cell_increment(i,j,k,RhoPotTemp_comp) += cell_values(i,j,k,ConsDensity_comp) * ( heating_rate_arr(i,j,k,0) + heating_rate_arr(i,j,k,1) );
            });
        }

        Real damp_strength = solveConfig.dampingSettings.damp_rate;

        if (solveConfig.dampingSettings.damp_temperature) {
            if ((is_slow_stage && !use_fast_rayleigh_uvt) || (!is_slow_stage && use_fast_rayleigh_uvt)) {
                int n  = RhoPotTemp_comp;
                int nr = ConsDensity_comp;
                int np = PrimPotTemp_comp;

                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    Real pottemp = cell_primitives(i,j,k,np);
                    Real damp_weight = d_damp_weight_at_lev[k];
                    cell_increment(i, j, k, n) -= damp_strength*damp_weight * (pottemp - theta_bar_rayl[k]) * cell_values(i,j,k,nr);
                });
            }
        }

        if (solveConfig.user_rhotheta_forcing && !solveConfig.user_rhotheta_forcing_post_step && is_slow_stage) {
            const int n = RhoPotTemp_comp;
            auto const& density_theta_src_arr = rhotheta_forcing->const_array(mfi);
            add_user_scalar_source(bx, cell_increment, cell_values, density_theta_src_arr, n,
                                   solveConfig.spatial_rhotheta_source ? SourceExtent::Field : SourceExtent::Column,
                                   solveConfig.forcing_on_primitive_vars);
        }

        if (solveConfig.user_moisture_forcing && is_slow_stage) {
            const int n = RhoMoist1_comp;
            auto const& density_moist_src_arr = rhoqt_forcing->const_array(mfi);
            add_user_scalar_source(bx, cell_increment, cell_values, density_moist_src_arr, n,
                                   solveConfig.spatial_moisture_source ? SourceExtent::Field : SourceExtent::Column,
                                   solveConfig.forcing_on_primitive_vars);
        }

        if (solveConfig.user_w_subsidence && is_slow_stage && solveConfig.run_theta_advection) {
            const int n = RhoPotTemp_comp;
            const int nr = ConsDensity_comp;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real invSpacingZ = (center_height_arr) ? one/ (center_height_arr(i,j,k+1) - center_height_arr(i,j,k-1)) : half_value*dxInv[2];
                Real Temp_hi = dptr_theta_plane(k+1) / dptr_density_plane(k+1);
                Real theta_low = dptr_theta_plane(k-1) / dptr_density_plane(k-1);
                Real mean_w_cc = half_value * (dptr_zvel_base_sub[k] + dptr_zvel_base_sub[k+1]);
                cell_increment(i, j, k, n) -= cell_values(i,j,k,nr) * mean_w_cc * (Temp_hi - theta_low) * invSpacingZ;
            });
        }

        if (solveConfig.user_w_subsidence && (solveConfig.moist_physics_kind != MoistureScheme::None) && is_slow_stage) {
            const int nv = RhoMoist1_comp;
            const int nr = ConsDensity_comp;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real invSpacingZ = (center_height_arr) ? one/ (center_height_arr(i,j,k+1) - center_height_arr(i,j,k-1)) : half_value*dxInv[2];
                Real vapor_mix_high = dptr_vapor_mix_plane(k+1) / dptr_density_plane(k+1);
                Real vapor_mix_low = dptr_vapor_mix_plane(k-1) / dptr_density_plane(k-1);
                Real cloud_mix_high = dptr_cloud_mix_plane(k+1) / dptr_density_plane(k+1);
                Real cloud_mix_low = dptr_cloud_mix_plane(k-1) / dptr_density_plane(k-1);
                Real mean_w_cc = half_value * (dptr_zvel_base_sub[k] + dptr_zvel_base_sub[k+1]);
                cell_increment(i, j, k, nv  ) -= cell_values(i,j,k,nr) * mean_w_cc * (vapor_mix_high - vapor_mix_low) * invSpacingZ;
                cell_increment(i, j, k, nv+1) -= cell_values(i,j,k,nr) * mean_w_cc * (cloud_mix_high - cloud_mix_low) * invSpacingZ;
            });
        }

        if (l_use_num_diffusion && is_slow_stage)
        {
            const Array4<const Real>& mf_scale_x   = mapfac[MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real>& mf_scale_y   = mapfac[MapFactorField::m_y]->const_array(mfi);

            FifthOrderDiffusion_Scal(bx, 0, 1, dt, solveConfig.numeric_mixing_coeff,
                                    cell_values, cell_values, cell_increment, mf_scale_x, mf_scale_y);

            FifthOrderDiffusion_Scal(bx, 1, 1, dt, solveConfig.numeric_mixing_coeff,
                                    cell_primitives, cell_values, cell_increment, mf_scale_x, mf_scale_y);


            if (tke_enabled && l_KE_diffusion) {
                FifthOrderDiffusion_Scal(bx, RhoTurbEnergy_comp, 1, dt, solveConfig.numeric_mixing_coeff,
                                        cell_primitives, cell_values, cell_increment, mf_scale_x, mf_scale_y);
            }

            FifthOrderDiffusion_Scal(bx, RhoTracer_comp, NTRACERS, dt, solveConfig.numeric_mixing_coeff,
                                    cell_primitives, cell_values, cell_increment, mf_scale_x, mf_scale_y);
        }

        if ( (solveConfig.absorbSettings.sponge_mode != AbsorberKind::None) && is_slow_stage) {
            const int n_micro_vars = S_data[InteriorVarIds::cons].nComp() - (NUM_DRY_COMPS + NTRACERS);
            ApplyAbsorberZoneBCsForCC(solveConfig.absorbSettings, geom, bx, cell_increment, cell_values, r0, th0, qv0, center_height_arr, n_micro_vars);
        }

        if (solveConfig.source_perturb_active(level) && is_slow_stage) {
            auto m_ixtype = S_data[InteriorVarIds::cons].boxArray().ixType();
            const amrex::Array4<const amrex::Real>& fluct_cell_arr = turb_pert_obj.fluct_cells[level].const_array(mfi);
            turb_pert_obj.apply_inflow(level, bx, RhoPotTemp_comp, m_ixtype, cell_increment, fluct_cell_arr);
        }

        if (use_canopy_turbulence) {
            AddCanopyEddyEnergySources(bx, cell_increment, cell_values, q_cell_prev->const_array(mfi),
                                xvel.const_array(mfi), yvel.const_array(mfi), zvel.const_array(mfi),
                                canopy_drag_mf->const_array(mfi), blank_cell_arr,
                                solveConfig.canopyMixing, static_cast<Real>(dt));
        }

        if (solveConfig.terrain_mode == TerrainKind::BodyForcing &&
           ((is_slow_stage && !use_obstacle_fast) || (!is_slow_stage && use_obstacle_fast))) {

            const Array4<const Real>& u = xvel.array(mfi);
            const Array4<const Real>& v = yvel.array(mfi);

            AMREX_ALWAYS_ASSERT(dptr_density_plane_if && dptr_theta_plane_if);
            if (solveConfig.immersed_fraction_stress) {
                const Array4<Real> wall_hflux_ext = (immersed_wall_heat_flux) ? immersed_wall_heat_flux->array(mfi) : Array4<Real>{};
                const Array4<Real> wall_target  = (immersed_wall_tke_target) ? immersed_wall_tke_target->array(mfi) : Array4<Real>{};
                const Array4<Real> wall_qflux_ext = (immersed_wall_moisture_flux) ? immersed_wall_moisture_flux->array(mfi) : Array4<Real>{};
                const auto& turb_lev = solveConfig.turbSettings[level];
                const bool wall_turb_energy = solveConfig.immersed_wall_tke && (turb_lev.rans_model == ClosureType::tkeTransport);
                GroundDrag_Scalar_FractionStress(bx, u, v, cell_values, blank_cell_arr, cell_increment, wall_hflux_ext, wall_target,
                                                             geom, solveConfig, dptr_density_plane_if, dptr_theta_plane_if,
                                                             static_cast<Real>(dt), static_cast<Real>(time),
                                                             wall_turb_energy, turb_lev.turb_visc_coeff_base, wall_qflux_ext,
                                                             turb_lev.rans_buoyancy_with_moisture);
            } else {
                GroundDrag_Scalar(bx, u, v, cell_values, blank_cell_arr, center_height_arr,
                                             cell_increment, geom, solveConfig, dptr_density_plane_if, dptr_theta_plane_if, time);
            }
        }

        if (solveConfig.bldg_forcing_enabled(level, geom) &&
           ((is_slow_stage && !use_obstacle_fast) || (!is_slow_stage && use_obstacle_fast))) {

            const Array4<const Real>& u = xvel.array(mfi);
            const Array4<const Real>& v = yvel.array(mfi);
            const Array4<const Real>& w = zvel.array(mfi);

            AMREX_ALWAYS_ASSERT(dptr_density_plane_if && dptr_theta_plane_if);
            BuildingDrag_Scalar(bx, u, v, w, cell_values, blank_cell_arr, center_height_arr,
                                           cell_increment, geom, solveConfig, dptr_density_plane_if, dptr_theta_plane_if, time);
        }

        if (solveConfig.quad_stream_radiation && vapor_on && is_slow_stage)
        {
            AMREX_ALWAYS_ASSERT((bx.smallEnd(2) == klo) && (bx.bigEnd(2) == khi));
            Real D    = Real(3.75e-6);
            Real F0   = 70;
            Real F1   = 22;
            Real decay_coef = 85;
            Real moist_thresh = Real(0.008);

            Box column_region = makeSlab(bx,2,klo);
            ParallelFor(column_region, [=]
                        AMREX_GPU_DEVICE(int i, int j, int  ) noexcept
            {
                Real optical_depth_total = zero;
                Real z_sfc_val = half_value * (center_height_arr(i,j,klo) + center_height_arr(i,j,klo-1));
                Real zi   = half_value * (center_height_arr(i,j,khi) + center_height_arr(i,j,khi-1));
                Real ice_rho_const = half_value * (cell_values(i,j,khi,ConsDensity_comp) + cell_values(i,j,khi-1,ConsDensity_comp));
                for (int k(klo+1); k<=khi+1; ++k) {
                    Real dz    = (center_height_arr) ? half_value * (center_height_arr(i,j,k) - center_height_arr(i,j,k-2)) : dx[2];
                    optical_depth_total += decay_coef * cell_values(i,j,k-1,ConsDensity_comp) * cell_values(i,j,k-1,RhoMoist2_comp) * dz;
                    Real total_water_hi = cell_values(i,j,k  ,RhoMoist1_comp) + cell_values(i,j,k  ,RhoMoist2_comp);
                    Real total_water_lo = cell_values(i,j,k-1,RhoMoist1_comp) + cell_values(i,j,k-1,RhoMoist2_comp);
                    if ( (total_water_lo > moist_thresh) && (total_water_hi < moist_thresh) ) {
                        zi   = half_value * (center_height_arr(i,j,k) + center_height_arr(i,j,k-1));
                        ice_rho_const = half_value * (cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp));
                    }
                }

                Real q_int   = zero;
                Real lower_height    = z_sfc_val;
                Real flux_low = F1*std::exp(-q_int) + F0*std::exp(-(optical_depth_total - q_int));
                if (lower_height > zi) {
                    flux_low += ice_rho_const * dry_spheat * D * ( std::pow(lower_height-zi,Real(4.)/three)/Real(4.) + (zi-z_sfc_val)*std::pow(lower_height-zi,one/three) ) ;
                }

                for (int k(klo); k<=khi; ++k) {
                    Real dz      = (center_height_arr) ? half_value * (center_height_arr(i,j,k+1) - center_height_arr(i,j,k-1)) : dx[2];
                    q_int       += decay_coef * cell_values(i,j,k,ConsDensity_comp) * cell_values(i,j,k,RhoMoist2_comp) * dz;

                    Real upper_height    = half_value * (center_height_arr(i,j,k+1) + center_height_arr(i,j,k));
                    Real flux_high = F1*std::exp(-q_int) + F0*std::exp(-(optical_depth_total - q_int));
                    if (upper_height > zi) {
                        flux_high += ice_rho_const * dry_spheat * D * ( std::pow(upper_height-zi,Real(4.)/three)/Real(4.) + (zi-z_sfc_val)*std::pow(upper_height-zi,one/three) ) ;
                    }

                    Real invSpacingZ   = (center_height_arr) ? one/ (half_value * (center_height_arr(i,j,k+1) - center_height_arr(i,j,k-1))) : dxInv[2];
                    Real dtheta_dt    = (flux_high - flux_low) * invSpacingZ / (-cell_values(i,j,k,ConsDensity_comp)*dry_spheat);
                    Real qv      = cell_values(i,j,k,RhoMoist1_comp)/cell_values(i,j,k,ConsDensity_comp);
                    Real inv_exner_val  = one/getExnerFromRhoTheta(cell_values(i,j,k,RhoPotTemp_comp), dry_r_over_spheat, qv);
                    cell_increment(i,j,k,RhoPotTemp_comp) += cell_values(i,j,k,ConsDensity_comp) * dtheta_dt * inv_exner_val;

                    flux_low = flux_high;
                }
            });
        }
    }
    }
}
