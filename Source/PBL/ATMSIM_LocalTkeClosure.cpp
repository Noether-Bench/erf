#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_DirectionSelector.H"
#include "AtmSim_Diffusion.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_TurbulenceState.H"
#include "ATMSIM_PBLModels.H"

#include <cmath>

using namespace amrex;

void
ComputeDiffusivityTkeLocal (double dt,
                       const MultiFab& xvel,
                       const MultiFab& yvel,
                       MultiFab& state_working,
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
    bool cons_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::state_bc].lo(2) == AtmSimBCType::ext_dir) );
    bool cons_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::state_bc].hi(2) == AtmSimBCType::ext_dir) );
    bool xvel_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::ext_dir) );
    bool xvel_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(2) == AtmSimBCType::ext_dir) );
    bool yvel_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(2) == AtmSimBCType::ext_dir) );
    bool yvel_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(2) == AtmSimBCType::ext_dir) );

    Real karman_const = VON_KARMAN;

    Real TINY_FLOOR    = Real(1.0e-12);
    Real EQ_Q_OVER_L_SQ_MIN    = zero;
    Real RATIO_REL_TOL   = Real(1.0e-7);
    Real DENOM_GUARD   = Real(1.0e-7);
    Real NO_TURB_THRESHOLD  = Real(1.0e-24);
    Real MIN_MIX_LENGTH    = Real(0.32);
    Real MIN_Q2   = Real(0.2);
    Real MIN_Q   = std::sqrt(MIN_Q2);
    Real SQ_SCALE   = Real(2.5);
    Real FH      = Real(1.01);

    Real G       = GRAVITY_ACCEL;
    Real ALPHA   = Real(0.3);
    Real INV_REF_TEMP    = one/Real(273.);
    Real L0_UPPER_LIMIT  = Real(1000.);
    Real L0_LOWER_LIMIT  = one;
    Real SURFACE_LENGTH_FRACTION    = Real(0.23);

    Real A1  = Real( 0.659888514560862645);
    Real A2x = Real( 0.6574209922667784586);
    Real B1  = Real(11.87799326209552761);
    Real B2  = Real( 7.226971804046074028);
    Real C1  = Real( 0.000830955950095854396);

    Real BTG    = INV_REF_TEMP*G;
    Real RB1    = one/B1;

    Real DEN_A_HEAT  = Real(9.)*A1*A2x*A2x*(Real(12.)*A1+three*B2)*BTG*BTG;
    Real DEN_A_MOM  = Real(18.)*A1*A1*A2x*(B2-three*A2x)*BTG;
    Real NUM_A_HEAT  = -Real(9.)*A1*A2x*A2x*BTG*BTG;
    Real NUM_A_MOM  = -three*A1*A2x*(three*A2x+three*B2*C1+Real(18.)*A1*C1-B2)*BTG;
    Real DEN_B_HEAT  = three*A2x*(Real(7.)*A1+B2)*BTG;
    Real DEN_B_MOM  = Real(6.)*A1*A1;
    Real EQ_B_HEAT  = A2x*B1*BTG+three*A2x*(Real(7.)*A1+B2)*BTG;
    Real EQ_B_MOM  = -A1*B1*(one-three*C1)+Real(6.)*A1*A1;
    Real NUM_B_HEAT  = -A2x*BTG;
    Real NUM_B_MOM  = A1*(one-three*C1);
    Real SLOPE_HEAT_BY_HEAT  = Real(9.)*A1*A2x*A2x*BTG;
    Real SLOPE_HEAT_BY_MOM  = Real(18.)*A1*A1*A2x*C1;
    Real SLOPE_MOM_BY_HEAT  = -three*A1*A2x*(three*A2x+three*B2*C1+Real(12.)*A1*C1-B2)*BTG;
    Real STAB_CONST_HEAT  = A2x;
    Real STAB_CONST_MOM  = A1*(one-three*C1);

    Real EQ_A_HEAT = Real(9.)*A1*A2x*A2x*B1*BTG*BTG
              + Real(9.)*A1*A2x*A2x*(Real(12.)*A1+three*B2)*BTG*BTG;
    Real EQ_A_MOM =  three*A1*A2x*B1*(three*A2x+three*B2*C1+Real(18.)*A1*C1-B2)*BTG
              + Real(18.)*A1*A1*A2x*(B2-three*A2x)*BTG;

    Real EQ_RATIO  = -EQ_A_HEAT/EQ_A_MOM;
    Real BUOY_GRAD_FLOOR = Real(1.E-9);
    Real SHEAR_GRAD_FLOOR = EQ_RATIO*BUOY_GRAD_FLOOR;

    Real UPPER_RATIO_RAW = (Real(18.)*EQ_RATIO*A1*A1*A2x*B2*C1*BTG + Real(9.)*A1*A2x*A2x*B2*BTG*BTG)
               / (EQ_RATIO*DEN_A_MOM+DEN_A_HEAT);
    Real UPPER_RATIO  = (one+RATIO_REL_TOL)*UPPER_RATIO_RAW;
    Real UPPER_RATIO_X3 = three*UPPER_RATIO;

    Real ABOVE_EQ_A_HEAT  = Real(27.)*A1*A2x*A2x*B2*BTG*BTG-DEN_A_HEAT*UPPER_RATIO_X3;
    Real ABOVE_EQ_A_MOM  = Real(54.)*A1*A1*A2x*B2*C1*BTG-DEN_A_MOM*UPPER_RATIO_X3;
    Real ABOVE_EQ_B_HEAT  = (Real(9.)*A1*A2x+three*A2x*B2)*BTG-DEN_B_HEAT*UPPER_RATIO_X3;
    Real ABOVE_EQ_B_MOM  = Real(18.)*A1*A1*C1-DEN_B_MOM*UPPER_RATIO_X3;
    Real ABOVE_EQ_C_TOTAL  = one-UPPER_RATIO_X3;
    Real ABOVE_EQ_C_INV = one/ABOVE_EQ_C_TOTAL;

    const Box& dbx = geom.Domain();
    const GeometryData geom_data = geom.data();
    const int dom_k_min = dbx.smallEnd(2);
    const int dom_k_max = dbx.bigEnd(2);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(mixCoeffMf,false); mfi.isValid(); ++mfi) {

        const Box&  bx = mfi.validbox();
        const Array4<Real      >& cell_values = state_working.array(mfi);
        const Array4<Real      >& eddy_k_arr    = mixCoeffMf.array(mfi);
        const Array4<Real const>& ucomp_fab      = xvel.array(mfi);
        const Array4<Real const>& vcomp_fab      = yvel.array(mfi);

        AMREX_ALWAYS_ASSERT(bx.smallEnd(2) == dbx.smallEnd(2) && bx.bigEnd(2) == dbx.bigEnd(2));

        int klo = bx.smallEnd(2);
        int khi = bx.bigEnd(2);
        Box xy_plane = makeSlab(bx,2,klo);

        const Box column_region = XyPlaneBox<AxisZ>(bx, IntVect{0,0,0});
        FArrayBox turb_vel_fab(bx,1,The_Async_Arena());
        FArrayBox column_sums_fab(column_region,2,The_Async_Arena());
        IArrayBox pbl_top_index(column_region,1,The_Async_Arena());
        column_sums_fab.setVal<RunOn::Device>(0);
        pbl_top_index.setVal<RunOn::Device>(khi);
        const Array4<Real> column_sums  = column_sums_fab.array();
        const Array4<Real> turb_vel  = turb_vel_fab.array();
        const Array4<int>  k_index_arr = pbl_top_index.array();

        const Array4<Real const> &z_node_arr = z_phys_nd->array(mfi);
        const Array4<Real const> &surface_height_arr = z_surface_node->const_array(mfi);
        const PBLRecipSpacing_T boundary_layer_dz_inv{z_phys_center->const_array(mfi)};
        const auto& dxInv = geom.InvCellSizeArray();

        const bool has_sfc_layer_zlo = (FaceLayers != nullptr);
        const auto sfc_ustar_view = (has_sfc_layer_zlo) ?
                                FaceLayers->get_u_scale(level)->const_array(mfi) : Array4<const Real>{};
        const stability_funcs l_sim_funcs = (has_sfc_layer_zlo) ? FaceLayers->stability_functions() : stability_funcs{};
        const auto temp_star_arr = (has_sfc_layer_zlo) ?
                                FaceLayers->get_t_scale(level)->const_array(mfi) : Array4<const Real>{};
        const auto moist_star_arr = (has_sfc_layer_zlo && moisture_active) ?
                                FaceLayers->get_q_scale(level)->const_array(mfi) : Array4<const Real>{};
        const auto mol_length_arr = (has_sfc_layer_zlo) ?
                                FaceLayers->get_mo_len(level)->const_array(mfi) : Array4<const Real>{};

        if (on_fitted_terrain) {
            ParallelFor(xy_plane, [=] AMREX_GPU_DEVICE (int i, int j, int  ) noexcept
            {
                for (int k(klo); k<=khi; ++k) {
                    Real q2 = two * cell_values(i,j,k,RhoTurbEnergy_comp) / cell_values(i,j,k,ConsDensity_comp);
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(q2 > zero, "KE must have a positive value");
                    turb_vel(i,j,k) = std::sqrt(q2);
                    if (q2<=MIN_Q2*FH) {
                        k_index_arr(i,j,0) = std::min(k,k_index_arr(i,j,0));
                    }
                }

                for (int k(klo); k<=k_index_arr(i,j,0); ++k) {
                    const Real dz   = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxInv,z_node_arr);
                    const Real HeightAboveSfc = Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr);
                    Gpu::Atomic::Add(&column_sums(i,j,0,0), HeightAboveSfc*turb_vel(i,j,k)*dz);
                    Gpu::Atomic::Add(&column_sums(i,j,0,1),      turb_vel(i,j,k)*dz);
                }
            });
        } else {
            ParallelFor(xy_plane, [=] AMREX_GPU_DEVICE (int i, int j, int  ) noexcept
            {
                for (int k(klo); k<=khi; ++k) {
                    Real q2 = two * cell_values(i,j,k,RhoTurbEnergy_comp) / cell_values(i,j,k,ConsDensity_comp);
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(q2 > zero, "KE must have a positive value");
                    turb_vel(i,j,k) = std::sqrt(q2);
                    if (q2<=MIN_Q2*FH) {
                        k_index_arr(i,j,0) = std::min(k,k_index_arr(i,j,0));
                    }
                }

                for (int k(klo); k<=k_index_arr(i,j,0); ++k) {
                    const Real HeightAboveSfc = (k + half_value)*geom_data.CellSize(2);
                    Gpu::Atomic::Add(&column_sums(i,j,0,0), HeightAboveSfc*turb_vel(i,j,k));
                    Gpu::Atomic::Add(&column_sums(i,j,0,1),      turb_vel(i,j,k));
                }
            });
        }

        ParallelFor(xy_plane, [=] AMREX_GPU_DEVICE (int i, int j, int  ) noexcept
        {
            int k_bltop = k_index_arr(i,j,0);

            Real l0 = std::max(std::min(ALPHA*column_sums(i,j,0,0)/column_sums(i,j,0,1),L0_UPPER_LIMIT),L0_LOWER_LIMIT);

            for (int k(klo); k<=khi; ++k) {
                const Real metric_zeta = on_fitted_terrain ? Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxInv,z_node_arr) : one;
                Real theta_v_gradient, dudz, dvdz;
                ColumnVerticalGradients(i, j, k,
                                              ucomp_fab, vcomp_fab, cell_values, dom_k_min, dom_k_max, boundary_layer_dz_inv(i,j,k),
                                              cons_dirichlet_bottom, cons_dirichlet_top,
                                              xvel_dirichlet_bottom, xvel_dirichlet_top,
                                              yvel_dirichlet_bottom, yvel_dirichlet_top,
                                              theta_v_gradient, dudz, dvdz,
                                              humid_indices, bl_strat);

                if (has_sfc_layer_zlo && k == dom_k_min) {
                    const Real k_frac   = on_fitted_terrain ?
                                        Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr) :
                                        (k + half_value)*geom_data.CellSize(2);
                    const Real rho    = cell_values(i,j,k,ConsDensity_comp);
                    const Real pottemp  = cell_values(i,j,k,RhoPotTemp_comp) / rho;
                    const Real qv     = (humid_indices.qv >= 0) ?
                                        cell_values(i,j,k,humid_indices.qv) / rho : zero;
                    const Real l_length_floor  = Real(1.0e-10);
                    const Real mo_length_clamped = std::copysign(std::max(std::fabs(mol_length_arr(i,j,0)),l_length_floor),mol_length_arr(i,j,0));
                    PBLSimilarityInputs sl;
                    sl.u_scale  = sfc_ustar_view(i,j,0);
                    sl.virt_temp_scale = ComputeVirtualTempScalePBL(temp_star_arr(i,j,0),
                                                        (moist_star_arr) ? moist_star_arr(i,j,0) : zero,
                                                        pottemp, qv, moisture_active);
                    sl.k_frac    = k_frac;
                    sl.zeta    = k_frac / mo_length_clamped;
                    sl.stab_fns   = l_sim_funcs;
                    AdjustGradientsForSurfaceLayer(sl, theta_v_gradient, dudz, dvdz);
                }

                Real GML = std::max(dudz*dudz + dvdz*dvdz, SHEAR_GRAD_FLOOR);
                Real GHL = theta_v_gradient;
                if (std::fabs(GHL)<=BUOY_GRAD_FLOOR) { GHL=BUOY_GRAD_FLOOR; }

                Real ELM;
                if (GHL >= BUOY_GRAD_FLOOR) {
                    if (GML/GHL <= EQ_RATIO) {
                        ELM = MIN_MIX_LENGTH;
                    } else {
                      Real ABOVE_EQ_A_TOTAL   = (ABOVE_EQ_A_MOM*GML+ABOVE_EQ_A_HEAT*GHL)*GHL;
                      Real ABOVE_EQ_B_TOTAL   = ABOVE_EQ_B_MOM*GML+ABOVE_EQ_B_HEAT*GHL;
                      Real STABLE_Q_OVER_L_SQ = (-half_value*ABOVE_EQ_B_TOTAL+std::sqrt(ABOVE_EQ_B_TOTAL*ABOVE_EQ_B_TOTAL*fourth-ABOVE_EQ_A_TOTAL*ABOVE_EQ_C_TOTAL))*ABOVE_EQ_C_INV;
                      Real LOVQ2X = one/STABLE_Q_OVER_L_SQ;
                      ELM = std::max(std::sqrt(LOVQ2X*turb_vel(i,j,k)*turb_vel(i,j,k)),MIN_MIX_LENGTH);
                    }
                } else {
                    Real DEN_A_TOTAL   = (DEN_A_MOM*GML+DEN_A_HEAT*GHL)*GHL;
                    Real DEN_B_TOTAL   = DEN_B_MOM*GML+DEN_B_HEAT*GHL;
                    Real UNSTABLE_Q_OVER_L_SQ = -half_value*DEN_B_TOTAL+std::sqrt(DEN_B_TOTAL*DEN_B_TOTAL*fourth-DEN_A_TOTAL);
                    Real LOVQ2X = one/(UNSTABLE_Q_OVER_L_SQ+DENOM_GUARD);
                    ELM = std::max(std::sqrt(LOVQ2X*turb_vel(i,j,k)*turb_vel(i,j,k)),MIN_MIX_LENGTH);
                }

                Real L;
                if (k>k_bltop) {
                    L = std::min((metric_zeta/dxInv[2])*SURFACE_LENGTH_FRACTION, ELM);
                } else {
                    const Real k_frac = on_fitted_terrain ? Compute_AGL_AtCellCenter(i,j,k,surface_height_arr,z_node_arr)
                                                                : (k + half_value)*geom_data.CellSize(2);
                    L = std::min(l0*karman_const*k_frac / (karman_const*k_frac + l0), ELM);
                }

                Real EQ_A_TOTAL  = (EQ_A_MOM*GML+EQ_A_HEAT*GHL)*GHL;
                Real EQ_B_TOTAL  = EQ_B_MOM*GML+EQ_B_HEAT*GHL;

                Real EQ_Q_OVER_L_SQ = -half_value*EQ_B_TOTAL+std::sqrt(EQ_B_TOTAL*EQ_B_TOTAL*fourth-EQ_A_TOTAL);

                if ( ((GML+GHL*GHL)<=NO_TURB_THRESHOLD) ||
                     ((GHL>=BUOY_GRAD_FLOOR) && ((GML/GHL)<=EQ_RATIO)) ||
                     (EQ_Q_OVER_L_SQ<=EQ_Q_OVER_L_SQ_MIN) ) {
                         L = MIN_MIX_LENGTH;
                         turb_vel(i,j,k) = MIN_Q;
                } else {
                    Real NUM_A_TOTAL=(NUM_A_MOM*GML+NUM_A_HEAT*GHL)*GHL;
                    Real NUM_B_TOTAL= NUM_B_MOM*GML+NUM_B_HEAT*GHL;

                    Real DEN_A_TOTAL=(DEN_A_MOM*GML+DEN_A_HEAT*GHL)*GHL;
                    Real DEN_B_TOTAL= DEN_B_MOM*GML+DEN_B_HEAT*GHL;
                    Real DEN_C= one;

                    Real RHS_POLY_A=-(NUM_A_TOTAL*DEN_B_TOTAL-NUM_B_TOTAL*DEN_A_TOTAL)*two;
                    Real RHS_POLY_B=- NUM_A_TOTAL*Real(4.);
                    Real RHS_POLY_C=- NUM_B_TOTAL*two;

                    Real LOVQ_TARGET=L/turb_vel(i,j,k);

                    Real LOVQ21=one/EQ_Q_OVER_L_SQ;
                    Real LOVQ11=std::sqrt(LOVQ21);
                    Real LOVQ31=LOVQ21*LOVQ11;
                    Real LOVQ41=LOVQ21*LOVQ21;
                    Real LOVQ51=LOVQ21*LOVQ31;

                    Real INV_DEN_1=one/(DEN_A_TOTAL*LOVQ41+DEN_B_TOTAL*LOVQ21+DEN_C);

                    Real RESIDUAL_DERIV_1=(RHS_POLY_A*LOVQ51+RHS_POLY_B*LOVQ31+RHS_POLY_C*LOVQ11)*INV_DEN_1*INV_DEN_1;

                    Real TURB_TIME_STEP = static_cast<Real>(dt);
                    Real LOVQ12 = amrex::max(LOVQ11+(LOVQ_TARGET-LOVQ11)*std::exp(RESIDUAL_DERIV_1*TURB_TIME_STEP),TINY_FLOOR);

                    Real LOVQ22=LOVQ12*LOVQ12;
                    Real LOVQ32=LOVQ22*LOVQ12;
                    Real LOVQ42=LOVQ22*LOVQ22;
                    Real LOVQ52=LOVQ22*LOVQ32;

                    Real INV_DEN_2=one/(DEN_A_TOTAL*LOVQ42+DEN_B_TOTAL*LOVQ22+DEN_C);
                    Real RESIDUAL_2 =-(NUM_A_TOTAL*LOVQ42+NUM_B_TOTAL*LOVQ22)*INV_DEN_2+RB1;
                    Real RESIDUAL_DERIV_2= (RHS_POLY_A*LOVQ52+RHS_POLY_B*LOVQ32+RHS_POLY_C*LOVQ12)*INV_DEN_2*INV_DEN_2;
                    Real NEWTON_STEP_2=RESIDUAL_2/RESIDUAL_DERIV_2;

                    Real LOVQ13 = amrex::max(LOVQ12-NEWTON_STEP_2+(NEWTON_STEP_2+LOVQ_TARGET-LOVQ12)*std::exp(RESIDUAL_DERIV_2*TURB_TIME_STEP),TINY_FLOOR);

                    Real LOVQ_NEW=LOVQ13;
                    if (LOVQ_NEW>TINY_FLOOR) {
                        turb_vel(i,j,k) = std::max(L/LOVQ_NEW,MIN_Q);
                        if (turb_vel(i,j,k)==MIN_Q) {L = MIN_MIX_LENGTH; }
                    } else {
                        L = MIN_MIX_LENGTH;
                        turb_vel(i,j,k) = MIN_Q;
                    }
                }


                cell_values(i,j,k,RhoTurbEnergy_comp) = half_value*cell_values(i,j,k,ConsDensity_comp)*turb_vel(i,j,k)*turb_vel(i,j,k);

                Real LOVQ2 = L*L/(turb_vel(i,j,k)*turb_vel(i,j,k));
                Real LOVQ4 = LOVQ2*LOVQ2;

                Real DEN_A_TOTAL=(DEN_A_MOM*GML+DEN_A_HEAT*GHL)*GHL;
                Real DEN_B_TOTAL= DEN_B_MOM*GML+DEN_B_HEAT*GHL;
                Real DEN_C= one;

                Real STAB_SLOPE_MOM=SLOPE_MOM_BY_HEAT*GHL;

                Real STAB_SLOPE_HEAT=SLOPE_HEAT_BY_MOM*GML+SLOPE_HEAT_BY_HEAT*GHL;

                Real INV_DEN=one/(DEN_A_TOTAL*LOVQ4+DEN_B_TOTAL*LOVQ2+DEN_C);

                Real SM=(STAB_SLOPE_MOM*LOVQ2+STAB_CONST_MOM)*INV_DEN;
                Real SH=(STAB_SLOPE_HEAT*LOVQ2+STAB_CONST_HEAT)*INV_DEN;
                Real SQ=SQ_SCALE*SH;

                const Real rho = cell_values(i,j,k,ConsDensity_comp);
                eddy_k_arr(i,j,k,EddyCoeffIds::Viscosity_v  ) = rho * L * turb_vel(i,j,k) * SM;
                eddy_k_arr(i,j,k,EddyCoeffIds::PotTemp_v) = rho * L * turb_vel(i,j,k) * SH;
                eddy_k_arr(i,j,k,EddyCoeffIds::TurbEnergy_v   ) = rho * L * turb_vel(i,j,k) * SQ;
                eddy_k_arr(i,j,k,EddyCoeffIds::Q_v    ) = rho * L * turb_vel(i,j,k) * SH;
                eddy_k_arr(i,j,k,EddyCoeffIds::MixingLength) = L;


            }
        });
    }
}
