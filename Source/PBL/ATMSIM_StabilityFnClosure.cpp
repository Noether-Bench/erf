#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_DirectionSelector.H"
#include "AtmSim_Diffusion.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_TurbulenceState.H"
#include "ATMSIM_PBLModels.H"

using namespace amrex;

#define MYNN25_DIAGNOSTIC_CHECKS 0

void
ComputeDiffusivityTkeStabFn (const MultiFab& xvel,
                          const MultiFab& yvel,
                          const MultiFab& state_working,
                          MultiFab& mixCoeffMf,
                          const Geometry& geom,
                          const TurbulenceConfig& turbSettings,
                          std::unique_ptr<SurfaceBoundary>& FaceLayers,
                          bool on_fitted_terrain,
                          bool moisture_active,
                          int level,
                          const BCRec* edge_rec_ptr,
                          bool  ,
                          const std::unique_ptr<MultiFab>& z_phys_nd,
                          const std::unique_ptr<MultiFab>& z_surface_node,
                          const std::unique_ptr<MultiFab>& z_phys_center,
                          const MoistureSlots& humid_indices)
{
    const BuoyancyTempKind bl_strat = turbSettings.pbl_buoyancy_temp_kind;
    auto eddy_nut_arr     = turbSettings.pbl_mynn_prognostic;
    auto level2   = turbSettings.pbl_mynn_diagnostic;

    Real turb_len_coef = eddy_nut_arr.turb_len_coef;
    const bool use_sfc_mixlen = eddy_nut_arr.use_surface_mixlen;

    bool cons_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::state_bc].lo(2) == AtmSimBCType::ext_dir) );
    bool cons_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::state_bc].hi(2) == AtmSimBCType::ext_dir) );
    bool xvel_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::ext_dir) );
    bool xvel_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(2) == AtmSimBCType::ext_dir) );
    bool yvel_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(2) == AtmSimBCType::ext_dir) );
    bool yvel_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(2) == AtmSimBCType::ext_dir) );

    Real eps = std::numeric_limits<Real>::epsilon();

    int dom_k_min = geom.Domain().smallEnd(2);
    int dom_k_max = geom.Domain().bigEnd(2);
    const GeometryData geom_data = geom.data();

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(mixCoeffMf,TileXYOnly()); mfi.isValid(); ++mfi) {

        const Box& bx = mfi.tilebox();
        const Array4<Real const>& cell_values = state_working.array(mfi);
        const Array4<Real      >& eddy_k_arr    = mixCoeffMf.array(mfi);
        const Array4<Real const>& ucomp_fab      = xvel.array(mfi);
        const Array4<Real const>& vcomp_fab      = yvel.array(mfi);

        const Box& dbx = geom.Domain();
        AMREX_ALWAYS_ASSERT(bx.smallEnd(2) == dbx.smallEnd(2) && bx.bigEnd(2) == dbx.bigEnd(2));

        const Box column_region = makeSlab(bx,2,0);
        FArrayBox turb_vel_fab(bx,1,The_Async_Arena());
        FArrayBox column_sums_fab(column_region,2,The_Async_Arena());
        column_sums_fab.setVal<RunOn::Device>(zero);
        const Array4<Real> column_sums = column_sums_fab.array();
        const Array4<Real> turb_vel = turb_vel_fab.array();

        if (on_fitted_terrain) {
            const Array4<Real const> &z_node_arr = z_phys_nd->array(mfi);
            const Array4<Real const> &surface_height_arr = z_surface_node->const_array(mfi);
            const auto recipCellSize = geom.InvCellSizeArray();
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                turb_vel(i,j,k) = std::sqrt(two * cell_values(i,j,k,RhoTurbEnergy_comp) / cell_values(i,j,k,ConsDensity_comp));
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(turb_vel(i,j,k) > zero, "KE must have a positive value");

                const Real HeightAboveSfc = Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr);
                const Real dz   = Evaluate_Metric_zeta_AtCellCenter(i,j,k,recipCellSize,z_node_arr);
                Gpu::Atomic::Add(&column_sums(i,j,0,0), HeightAboveSfc*turb_vel(i,j,k)*dz);
                Gpu::Atomic::Add(&column_sums(i,j,0,1),      turb_vel(i,j,k)*dz);
            });
        } else {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                turb_vel(i,j,k) = std::sqrt(two * cell_values(i,j,k,RhoTurbEnergy_comp) / cell_values(i,j,k,ConsDensity_comp));
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(turb_vel(i,j,k) > zero, "KE must have a positive value");


                const Real HeightAboveSfc = (k + half_value)*geom_data.CellSize(2);
                Gpu::Atomic::Add(&column_sums(i,j,0,0), HeightAboveSfc*turb_vel(i,j,k));
                Gpu::Atomic::Add(&column_sums(i,j,0,1),      turb_vel(i,j,k));
            });
        }

        Real karman_const   = VON_KARMAN;
        Real gravity_value = GRAVITY_ACCEL;

        const auto& mean_temp_mf = FaceLayers->get_surface_mean(level,5);
        const auto& mean_moisture_mf = FaceLayers->get_surface_mean(level,4);
        const auto& fric_vel_mf = FaceLayers->get_u_scale(level);
        const stability_funcs l_sim_funcs = FaceLayers->stability_functions();
        const auto& temp_scale_mf = FaceLayers->get_t_scale(level);
        const auto& qstar_field = FaceLayers->get_q_scale(level);

        const auto& temp_mean_arr     = mean_temp_mf->const_array(mfi);
        const auto& mixr_avg_arr     = mean_moisture_mf->const_array(mfi);
        const auto& sfc_ustar_view = fric_vel_mf->const_array(mfi);
        const auto& temp_star_arr = temp_scale_mf->const_array(mfi);
        const auto& moist_star_arr = (moisture_active) ? qstar_field->const_array(mfi) : Array4<Real>{};

        const Array4<Real const> z_node_arr = z_phys_nd->const_array(mfi);
        const Array4<Real const> surface_height_arr = z_surface_node->const_array(mfi);
        const PBLRecipSpacing_T boundary_layer_dz_inv{z_phys_center->const_array(mfi)};

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real theta_v_gradient, dudz, dvdz;
            ColumnVerticalGradients(i, j, k,
                                          ucomp_fab, vcomp_fab, cell_values, dom_k_min, dom_k_max, boundary_layer_dz_inv(i,j,k),
                                          cons_dirichlet_bottom, cons_dirichlet_top,
                                          xvel_dirichlet_bottom, xvel_dirichlet_top,
                                          yvel_dirichlet_bottom, yvel_dirichlet_top,
                                          theta_v_gradient, dudz, dvdz,
                                          humid_indices, bl_strat);

            Real theta_lowest = temp_mean_arr(i,j,0);
            Real qv0    = mixr_avg_arr(i,j,0);
            Real sfc_sens_val = -sfc_ustar_view(i,j,0) * temp_star_arr(i,j,0);
            Real ground_latent_flux{0};
            if (moisture_active) {
                ground_latent_flux = -sfc_ustar_view(i,j,0) * moist_star_arr(i,j,0);
                sfc_sens_val *= (one + virtual_temp_coef*qv0);
                sfc_sens_val += virtual_temp_coef * theta_lowest * ground_latent_flux;
            }

            Real mo_length_raw;
            if (std::abs(sfc_sens_val) > eps && sfc_ustar_view(i,j,0) > eps) {
                mo_length_raw = -( theta_lowest * sfc_ustar_view(i,j,0)*sfc_ustar_view(i,j,0)*sfc_ustar_view(i,j,0) )
                           / ( karman_const * gravity_value * sfc_sens_val );
            } else {
                mo_length_raw = std::numeric_limits<Real>::max();
            }

            AMREX_ASSERT(mo_length_raw != 0);
            const Real k_frac = on_fitted_terrain ? Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr) :
                                                          (k + half_value)*geom_data.CellSize(2);
            const Real zeta = k_frac/mo_length_raw;
            Real l_S;
            if (zeta >= one) {
                l_S = VON_KARMAN*k_frac/Real(3.7);
            } else if (zeta >= 0) {
                l_S = VON_KARMAN*k_frac/(one + Real(2.7) * zeta);
            } else {
                l_S = VON_KARMAN*k_frac*std::pow(one - Real(100.0) * zeta, Real(0.2));
            }

            if (k == dom_k_min) {
                PBLSimilarityInputs sl;
                sl.u_scale  = sfc_ustar_view(i,j,0);
                sl.virt_temp_scale = ComputeVirtualTempScalePBL(temp_star_arr(i,j,0),
                                                    (moisture_active) ? moist_star_arr(i,j,0) : zero,
                                                    theta_lowest, qv0, moisture_active);
                sl.k_frac    = k_frac;
                sl.zeta    = zeta;
                sl.stab_fns   = l_sim_funcs;
                AdjustGradientsForSurfaceLayer(sl, theta_v_gradient, dudz, dvdz);
            }

            Real l_T;
            if (column_sums(i,j,0,1) > zero) {
                l_T = turb_len_coef*column_sums(i,j,0,0)/column_sums(i,j,0,1);
            } else {
                l_T = std::numeric_limits<Real>::max();
            }

            Real l_B;
            if (theta_v_gradient > zero) {
                Real buoyancy_freq = std::sqrt(GRAVITY_ACCEL/theta_lowest * theta_v_gradient);
                if (zeta < zero) {
                    Real qc = GRAVITY_ACCEL/theta_lowest * sfc_sens_val * l_T;
                    qc = std::pow(qc,one/three);
                    l_B = (one + Real(5.0)*std::sqrt(qc/(buoyancy_freq * l_T))) * turb_vel(i,j,k)/buoyancy_freq;
                } else {
                    l_B = turb_vel(i,j,k) / buoyancy_freq;
                }
            } else {
                l_B = std::numeric_limits<Real>::max();
            }

            Real Lm;
            if (eddy_nut_arr.config == MYNNLengthConfig::ReducedLengthScale) {
                Lm = std::pow(one/(l_S*l_S) + one/(l_T*l_T) + one/(l_B*l_B), -half_value);
            } else {
                Lm = one / (one/l_S + one/l_T + one/l_B);
            }
            if (use_sfc_mixlen && k == dom_k_min) {
                Lm = l_S;
            }

            Real shearProduction  = dudz*dudz + dvdz*dvdz;
            Real buoyancyProduction   = -(GRAVITY_ACCEL/theta_lowest) * theta_v_gradient;
            Real mixlen_sq_over_q_sq = Lm*Lm/(turb_vel(i,j,k)*turb_vel(i,j,k));
            Real GM         = mixlen_sq_over_q_sq * shearProduction;
            Real GH         = mixlen_sq_over_q_sq * buoyancyProduction;

            Real Rf  = level2.compute_flux_richardson(GM, GH);
            Real SM2 = level2.mom_stability_func(Rf);
            Real qe2 = eddy_nut_arr.B1 * Lm*Lm * SM2 * (one-Rf) * shearProduction;
            Real qe  = (qe2 < zero) ? zero : amrex::max(std::sqrt(qe2),eps);

            Real realizability_factor  = (turb_vel(i,j,k) >= qe) ? one : turb_vel(i,j,k) / qe;

            auto [SM, SH, SQ] = eddy_nut_arr.evaluate_stability_funcs(GM,GH,realizability_factor);

            SM = amrex::min(amrex::max(SM, eddy_nut_arr.stab_mom_min), eddy_nut_arr.stab_mom_max);
            SH = amrex::min(amrex::max(SH, eddy_nut_arr.stab_heat_min), eddy_nut_arr.stab_heat_max);
            SQ = amrex::min(amrex::max(SQ, eddy_nut_arr.stab_moist_min), eddy_nut_arr.stab_moist_max);
#if MYNN25_DIAGNOSTIC_CHECKS
            if (SM == eddy_nut_arr.stab_mom_min) {
                Warning("SM clipped at min val");
            } else if (SM == eddy_nut_arr.stab_mom_max) {
                Warning("SM clipped at max val");
            }
            if (SH == eddy_nut_arr.stab_heat_min) {
                Warning("SH clipped at min val");
            } else if (SH == eddy_nut_arr.stab_heat_max) {
                Warning("SH clipped at max val");
            }
#endif

            const Real rho = cell_values(i,j,k,ConsDensity_comp);
            eddy_k_arr(i,j,k,EddyCoeffIds::Viscosity_v)   = rho * Lm * turb_vel(i,j,k) * SM;
            eddy_k_arr(i,j,k,EddyCoeffIds::PotTemp_v) = rho * Lm * turb_vel(i,j,k) * SH;
            eddy_k_arr(i,j,k,EddyCoeffIds::TurbEnergy_v)    = rho * Lm * turb_vel(i,j,k) * SQ;


            eddy_k_arr(i,j,k,EddyCoeffIds::Q_v) = rho * Lm * turb_vel(i,j,k) * SH;

            eddy_k_arr(i,j,k,EddyCoeffIds::MixingLength) = Lm;
        });
    }
}
