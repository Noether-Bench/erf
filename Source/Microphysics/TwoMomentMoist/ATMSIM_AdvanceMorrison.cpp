#include <string>
#include <vector>
#include <memory>
#include <complex>
#include <cmath>

#include <AMReX_Math.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_TableData.H>
#include <AMReX_MultiFabUtil.H>

#include "ATMSIM.H"
#include "AtmSim_NumConst.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_TwoMomentScheme.H"
#include "ATMSIM_TwoMomentEffectiveRadius.H"

using namespace amrex;

#include "ATMSIM_TwoMomentGammaFunction.H"
#include "ATMSIM_TwoMomentVaporPressure.H"

namespace MicFieldIdx {
    enum  {
           cloud_slope = 0,
           ice_slope,
           slope_s,
           slope_r,
           slope_g,
           cloud_dist_coef,
           n0i,
           n0s,
           n0r,
           n0g,
           cloud_gamma_shape,
           cloud_mass_ten,
           ice_mass_ten,
           snow_mass_ten,
           rain_mass_ten,
           ice_num_ten,
           snow_num_ten,
           rain_num_ten,
           cloud_mass_3d,
           ice_mass_3d,
           snow_mass_3d,
           rain_mass_3d,
           ice_num_3d,
           snow_num_3d,
           rain_num_3d,
           temp_ten,
           vapor_mass_ten,
           t3d,
           vapor_mass_3d,
           pres,
           dzq,
           w3d,
           cloud_num_3d,
           cloud_num_ten,
           graup_mass_ten,
           graup_num_ten,
           graup_mass_3d,
           graup_num_3d,
           graup_fall_ten,
           rain_fall_ten,
           ice_fall_ten,
           snow_fall_ten,
           cloud_fall_ten,
           rain_col_1d,
           snow_col_1d,
           ice_col_1d,
           rainfall_rt,
           snow_rate,
           snow_part,
           graupel_part,
           rain_only_part,
           snow_only_part,
           eff_radius_c,
           effi,
           eff_radius_s,
           eff_radius_r,
           eff_radius_g,
           rho,
           mu,
           ain,
           arn,
           asn,
           acn,
           agn,
           qi_updated,
           qr_updated,
           ni_updated,
           qg_updated,
           ng_updated,
           uni,
           umi,
           umr,
           fr,
           fi,
           fni,
           fg,
           fng,
           max_fall_rate,
           fall_flux_r,
           fall_flux_i,
           fall_flux_ni,
           fall_tend_r,
           fall_tend_i,
           fall_tend_ni,
           qs_updated,
           ns_updated,
           ums,
           uns,
           fs,
           fns,
           fall_flux_s,
           fall_flux_ns,
           fall_flux_g,
           fall_flux_ng,
           fall_tend_s,
           fall_tend_ns,
           unr,
           fall_tend_g,
           fall_tend_ng,
           qc_updated,
           nc_updated,
           unc,
           umc,
           ung,
           umg,
           fc,
           fall_flux_c,
           fall_flux_nc,
           fall_tend_c,
           fall_tend_nc,
           fnc,
           nr_updated,
           fall_flux_nr,
           fall_tend_nr,
           fnr,
           slope_adj_s,
           slope_adj_r,
           slope_adj_i,
           slope_adj_c,
           slope_adj_g,
           lat_sub_idx,
           lat_vap_idx,
           cpm,
           xlf,
           IndexTotal
    };
}

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real drop_to_mix_ratio (const Real drop_const, const Real rho_atmsim) noexcept
{
    return drop_const * Real(1.0e6) / rho_atmsim;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void remove_fall_tendency (Array4<Real> const& state, int i, int j, int k,
                           int tend_comp, int rate_comp, int mix_comp, Real dt, int nstep) noexcept
{
    state(i,j,k,rate_comp) = state(i,j,k,rate_comp) - state(i,j,k,tend_comp) / nstep / state(i,j,k,MicFieldIdx::rho);
    state(i,j,k,mix_comp) = state(i,j,k,mix_comp) - state(i,j,k,tend_comp) * dt / nstep;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void deposit_fall_tendency (Array4<Real> const& state, int i, int j, int k,
                            int tend_comp, int rate_comp, int mix_comp, Real dt, int nstep) noexcept
{
    state(i,j,k,rate_comp) = state(i,j,k,rate_comp) + state(i,j,k,tend_comp) / nstep / state(i,j,k,MicFieldIdx::rho);
    state(i,j,k,mix_comp) = state(i,j,k,mix_comp) + state(i,j,k,tend_comp) * dt / nstep;
}

}

    void
    TwoMomentMoist::Advance (const Real& advance_timestep,
                       const SolverSettings& sc)
    {
        m_settling_flux.reset(advance_timestep);

        if (!m_column_layout.is_gather_required()) {
            StepColumns(advance_timestep, sc);
            return;
        }

        amrex::Array<SharedFabHandle, MicVar_TwoMoment::VarCount> saved;
        m_column_layout.gather(mic_field_ptrs, saved);
        MultiFab* z_nodes_saved = m_height_nodes;
        auto z_nodes_col = m_column_layout.gather_node_centered(m_height_nodes);
        m_height_nodes = z_nodes_col.get();
        auto sed_down_saved = m_settling_flux.down;
        m_settling_flux.down = m_column_layout.gather_single_field(*sed_down_saved);
        const MultiFab* sed_inflow_saved = m_sedimentation_inflow;
        auto sed_inflow_col = (m_sedimentation_inflow) ? m_column_layout.gather_single_field(*m_sedimentation_inflow) : nullptr;
        m_sedimentation_inflow = sed_inflow_col.get();

        StepColumns(advance_timestep, sc);

        m_sedimentation_inflow = sed_inflow_saved;
        sed_down_saved->ParallelCopy(*m_settling_flux.down);
        m_settling_flux.down = sed_down_saved;
        m_height_nodes = z_nodes_saved;
        m_column_layout.scatter(mic_field_ptrs, saved);
    }

    void
    TwoMomentMoist::StepColumns (const Real& advance_timestep,
                              const SolverSettings& sc)
    {
        bool enable_condensation = m_allow_cond;

        Real dt = advance_timestep;

        ParmParse pp("sim");
        bool use_mic_cpp_answer = true;
        pp.queryAdd("use_mic_cpp_answer", use_mic_cpp_answer);
        if (!use_mic_cpp_answer) {
            Abort("sim.use_mic_cpp_answer = false requires the TwoMomentMoist Fortran bridge "
                  "(USE_MORR_FORT=TRUE or ATMSIM_ENABLE_MORR_FORT=ON)");
        }

        bool run_mic_cpp  =  use_mic_cpp_answer;
        bool run_morr_fort = !run_mic_cpp;

        const bool use_common_sat = sc.force_shared_saturation;
        const SaturationFormula saturation_formula = sc.saturation_scheme;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(use_common_sat && run_morr_fort),
            "TwoMomentMoist: sim.force_shared_saturation = true requires sim.use_mic_cpp_answer = true; "
            "the Fortran scheme always uses its own POLYSVP");

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!run_morr_fort || m_column_layout.is_full_column_layout(),
            "TwoMomentMoist: sim.use_mic_cpp_answer = false requires every box to span the domain in z "
            "(no grids split in z, and no refined levels short of the domain top or bottom)");

        const int domain_vert_lo = m_geom.Domain().smallEnd(2);

        std::string filename = std::string("output_cpp") + std::to_string(use_mic_cpp_answer) + ".txt";

        Real m_drop_number = TwoMomentRadius::default_droplet_numconc;
        pp.queryAdd("morrison_ndcnst", m_drop_number);

        const Real level_spacing = m_geom.CellSize(2);

        const IntVect mic_tile_size = run_morr_fort ? IntVect::TheZeroVector() : TileXYOnly();
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion() && !run_morr_fort)
#endif
        for (MFIter mfi(*mic_field_ptrs[MicVar_TwoMoment::qcl],mic_tile_size); mfi.isValid(); ++mfi)
        {
          auto box = mfi.tilebox();

          if (!box.ok()) {
              continue;
          }

          auto const& pot_temp_arr = mic_field_ptrs[MicVar_TwoMoment::pottemp]->array(mfi);

          auto const& vapor_arr  = mic_field_ptrs[MicVar_TwoMoment::qv]->array(mfi);

          auto const& cloud_liq_arr = mic_field_ptrs[MicVar_TwoMoment::qcl]->array(mfi);
          auto const& rain_mass_arr = mic_field_ptrs[MicVar_TwoMoment::qpr]->array(mfi);
          auto const& ice_mass_arr = mic_field_ptrs[MicVar_TwoMoment::qci]->array(mfi);
          auto const& snow_mass_arr = mic_field_ptrs[MicVar_TwoMoment::qps]->array(mfi);
          auto const& graup_mass_arr = mic_field_ptrs[MicVar_TwoMoment::qpg]->array(mfi);

          auto const& cloud_num_arr = mic_field_ptrs[MicVar_TwoMoment::nc]->array(mfi);
          auto const& ice_num_arr = mic_field_ptrs[MicVar_TwoMoment::ni]->array(mfi);
          auto const& rain_num_arr = mic_field_ptrs[MicVar_TwoMoment::nr]->array(mfi);
          auto const& snow_num_arr = mic_field_ptrs[MicVar_TwoMoment::ns]->array(mfi);
          auto const& graup_num_arr = mic_field_ptrs[MicVar_TwoMoment::ng]->array(mfi);

          auto const& rho_fab_view         = mic_field_ptrs[MicVar_TwoMoment::rho]->array(mfi);
          auto const& pres_arr        = mic_field_ptrs[MicVar_TwoMoment::pres]->array(mfi);
          auto const& rain_acc_view  = mic_field_ptrs[MicVar_TwoMoment::rain_precip_sum]->array(mfi);
          auto const& snow_total_arr  = mic_field_ptrs[MicVar_TwoMoment::snow_precip_sum]->array(mfi);
          auto const& graupel_total_arr = mic_field_ptrs[MicVar_TwoMoment::graupel_precip_sum]->array(mfi);
          auto const& precip_total_arr  = mic_field_ptrs[MicVar_TwoMoment::total_precip_sum]->array(mfi);
          auto const& w_comp_view           = mic_field_ptrs[MicVar_TwoMoment::omega]->array(mfi);
          auto const& sed_down_arr         = m_settling_flux.down->array(mfi);
          const auto precip_inflow_view = (m_sedimentation_inflow) ? m_sedimentation_inflow->const_array(mfi)
                                                 : Array4<const Real>{};


          const int ilo = box.loVect()[0];
          const int ihi = box.hiVect()[0];
          const int jlo = box.loVect()[1];
          const int jhi = box.hiVect()[1];
          const int klo = box.loVect()[2];
          const int khi = box.hiVect()[2];

          Box grown_box(box); grown_box.grow(3);

          const Box& fab_box = mfi.fabbox();

          Arena* Chosen_Arena = The_Async_Arena();

          FArrayBox exner_fab(fab_box, 1, Chosen_Arena);
          auto const& exner_scratch_arr = exner_fab.array();

          const Real p0 = Real(100000.0);

          const Real rd_over_cp = m_rdOverCp;

          ParallelFor(fab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            exner_scratch_arr(i,j,k) = std::pow((pres_arr(i,j,k)) / p0, rd_over_cp);
          });

          FArrayBox cell_dz_fab(fab_box, 1, Chosen_Arena);
          auto const& cell_dz_arr = cell_dz_fab.array();

          const Array4<const Real> z_field_view = (m_height_nodes) ? m_height_nodes->const_array(mfi) : Array4<const Real> {};
          ParallelFor(fab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            cell_dz_arr(i,j,k) = (z_field_view) ? Real(0.25) * ( (z_field_view(i  ,j  ,k+1) - z_field_view(i  ,j  ,k))
                                                   + (z_field_view(i+1,j  ,k+1) - z_field_view(i+1,j  ,k))
                                                   + (z_field_view(i  ,j+1,k+1) - z_field_view(i  ,j+1,k))
                                                   + (z_field_view(i+1,j+1,k+1) - z_field_view(i+1,j+1,k)) ) : level_spacing;
          });

          Box flat_fab_box(fab_box); flat_fab_box.makeSlab(2,0);

          FArrayBox    rain_step_fab(flat_fab_box, 1, Chosen_Arena);
          FArrayBox         snow_frac_fab(flat_fab_box, 1, Chosen_Arena);
          FArrayBox    snow_step_fab(flat_fab_box, 1, Chosen_Arena);
          FArrayBox graupel_step_fab(flat_fab_box, 1, Chosen_Arena);

          auto const& rain_step_arr = rain_step_fab.array();
          auto const& snow_frac_arr      = snow_frac_fab.array();
          auto const& snow_step_arr = snow_step_fab.array();
          auto const& graupel_step_arr = graupel_step_fab.array();

          ParallelFor(flat_fab_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            rain_step_arr(i,j,k)    = Real(0);
            snow_frac_arr(i,j,k)         = Real(0);
            snow_step_arr(i,j,k)    = Real(0);
            graupel_step_arr(i,j,k) = Real(0);
          });

          FArrayBox height_fab(Box(IntVect(ilo, jlo, 0), IntVect(ihi, jhi, 0)), 1, Chosen_Arena);
          [[maybe_unused]] auto const& plane_scratch_arr = height_fab.array();

          int m_act_scheme = 2;
          int m_number_mode = 1;

          int m_liq_flag = 0;
          int m_nuc_flag = 0;
          int m_graup_flag = 0;
          int m_hail_flag = 0;

          if(sc.moist_physics_kind == MoistureScheme::TwoMomentNoIce) {
            m_liq_flag = 1;
            m_nuc_flag = 0;
            m_graup_flag = 1;
            m_hail_flag = 0;
          }

          Real m_circle_ratio;
          Real m_R;
          Real m_gas_const_dry;
          Real m_vapor_gas_const;
          Real m_g;
          Real m_rd_over_rv;

          Real m_rho_surface_air;
          Real m_rho_water;
          Real m_rho_ice;
          Real m_rho_snow;
          Real m_rho_graupel;

          Real m_speed_a_i, m_speed_b_i;
          Real m_bc;
          Real m_speed_a_s, m_speed_b_s;
          Real m_ar, m_speed_b_r;
          Real m_speed_a_g, m_speed_b_g;

          Real m_immers_a;
          Real m_immers_b;
          Real m_eff_rain;
          Real m_dcrit_snow;
          Real m_ref_mass_i;
          Real m_ref_mass_g;
          Real m_vent_a_s;
          Real m_vent_b_s;
          Real m_vent_a_r;
          Real m_vent_b_r;
          Real m_min_mix_ratio;
          Real m_eff_ice;
          Real m_eff_ci;
          Real m_cp_water;
          Real m_aerosol_radius;
          Real m_mass_mult;

          Real m_mass_c_i, m_mass_d_i;
          Real m_mass_c_s, m_mass_d_s;
          Real m_mass_c_g, m_mass_d_g;

          Real m_slope_max_i, m_slope_min_i;
          Real m_slope_max_r, m_slope_min_r;
          Real m_slope_max_s, m_slope_min_s;
          Real m_slope_max_g, m_slope_min_g;


          Real m_aer_num1;
          Real m_aer_num2;

          Real m_mcoef1, m_mcoef2, m_mcoef3, m_mcoef4, m_mcoef5;
          Real m_mcoef6, m_mcoef7, m_mcoef8, m_mcoef9, m_mcoef10;
          Real m_mcoef11, m_mcoef12, m_mcoef13, m_mcoef14, m_mcoef15;
          Real m_mcoef16, m_mcoef17, m_mcoef18, m_mcoef19, m_mcoef20;
          Real m_mcoef21, m_mcoef22, m_mcoef23, m_mcoef24, m_mcoef25;
          Real m_mcoef26, m_mcoef27, m_mcoef28, m_mcoef29;
          Real m_mcoef31, m_mcoef32, m_mcoef34, m_mcoef35;
          Real m_mcoef36, m_mcoef37, m_mcoef38, m_mcoef39, m_mcoef40;
          Real m_mcoef41;

          m_number_mode = 1;
          m_circle_ratio = Real(3.1415926535897932384626434);

          m_R    = Real(287.0);
          m_gas_const_dry   = Real(287.0);
          m_vapor_gas_const   = Real(461.6);
          m_g    = Real(9.81);
          m_rd_over_rv = m_gas_const_dry / m_vapor_gas_const;

          m_rho_surface_air = Real(85000.0)/(Real(287.15)*Real(273.15));

          m_rho_water = TwoMomentRadius::fluid_density;
          m_rho_ice = TwoMomentRadius::ice_rho_const;
          m_rho_snow = Real(100.0);

          if (m_hail_flag == 0) {
            m_rho_graupel = Real(400.0);
          } else {
            m_rho_graupel = Real(900.0);
          }

          m_speed_a_i = Real(700.0);
          m_speed_b_i = one;

          m_bc = Real(2);

          m_speed_a_s = Real(11.72);
          m_speed_b_s = Real(0.41);

          m_ar = Real(841.99667);
          m_speed_b_r = Real(0.8);

          if (m_hail_flag == 0) {
            m_speed_a_g = Real(19.3);
            m_speed_b_g = Real(0.37);
          } else {
            m_speed_a_g = Real(114.5);
            m_speed_b_g = half_value;
          }

          m_immers_a = Real(0.66);
          m_immers_b = Real(100.0);
          m_eff_rain  = one;
          m_dcrit_snow  = TwoMomentRadius::dcs;
          m_ref_mass_i  = Real(4.0)/three*m_circle_ratio*m_rho_ice*amrex::Math::powi<3>(Real(10.0E-6));
          m_ref_mass_g  = Real(1.6E-10);

          m_vent_a_s = Real(0.86);
          m_vent_b_s = Real(0.28);
          m_vent_a_r = Real(0.78);
          m_vent_b_r = Real(0.308);

          m_min_mix_ratio = TwoMomentRadius::mix_floor_small;

          m_eff_ice = Real(0.1);
          m_eff_ci = Real(0.7);

          m_cp_water = Real(4187.0);

          m_mass_c_i = m_rho_ice * m_circle_ratio / Real(6.0);
          m_mass_d_i = three;
          m_mass_c_s = m_rho_snow * m_circle_ratio / Real(6.0);
          m_mass_d_s = three;
          m_mass_c_g = m_rho_graupel * m_circle_ratio / Real(6.0);
          m_mass_d_g = three;

          m_aerosol_radius = Real(0.1E-6);

          m_mass_mult = Real(4.0)/three*m_circle_ratio*m_rho_ice*amrex::Math::powi<3>(Real(5.0E-6));

          m_slope_max_i = TwoMomentRadius::slope_max_ice;
          m_slope_min_i = TwoMomentRadius::slope_min_ice;
          m_slope_max_r = one/Real(20.0E-6);
          m_slope_min_r = one/Real(2800.0E-6);
          m_slope_max_s = one/Real(10.0E-6);
          m_slope_min_s = one/Real(2000.0E-6);
          m_slope_max_g = one/Real(20.0E-6);
          m_slope_min_g = one/Real(2000.0E-6);

          if (m_act_scheme == 1) {
          }

          if (m_act_scheme == 2) {

            m_aer_num1 = Real(72.2E6);

            m_aer_num2 = Real(1.8E6);
          }

          m_mcoef1 = gamma_eval(one + m_mass_d_s) * m_mass_c_s;
          m_mcoef2 = gamma_eval(one + m_mass_d_g) * m_mass_c_g;
          m_mcoef3 = gamma_eval(Real(4.0) + m_speed_b_s) / Real(6.0);
          m_mcoef4 = gamma_eval(Real(4.0) + m_speed_b_r) / Real(6.0);
          m_mcoef5 = gamma_eval(one + m_speed_b_s);
          m_mcoef6 = gamma_eval(one + m_speed_b_r);
          m_mcoef7 = gamma_eval(Real(4.0) + m_speed_b_g) / Real(6.0);
          m_mcoef8 = gamma_eval(one + m_speed_b_g);
          m_mcoef9 = gamma_eval(Real(5.0)/Real(2) + m_speed_b_r/Real(2));
          m_mcoef10 = gamma_eval(Real(5.0)/Real(2) + m_speed_b_s/Real(2));
          m_mcoef11 = gamma_eval(Real(5.0)/Real(2) + m_speed_b_g/Real(2));
          m_mcoef12 = gamma_eval(one + m_mass_d_i) * m_mass_c_i;
          m_mcoef13 = gamma_eval(m_speed_b_s + three) * m_circle_ratio / Real(4.0) * m_eff_ci;
          m_mcoef14 = gamma_eval(m_speed_b_g + three) * m_circle_ratio / Real(4.0) * m_eff_ci;
          m_mcoef15 = -Real(1108.0) * m_eff_ice * std::pow(m_circle_ratio, (one-m_speed_b_s)/three) *
            std::pow(m_rho_snow, (-Real(2)-m_speed_b_s)/three) / (Real(4.0)*Real(720.0));
          m_mcoef16 = gamma_eval(m_speed_b_i + three) * m_circle_ratio / Real(4.0) * m_eff_ci;
          m_mcoef17 = Real(4.0) * Real(2) * three * m_rho_surface_air * m_circle_ratio * m_eff_ci * m_eff_ci *
            gamma_eval(Real(2)*m_speed_b_s + Real(2)) / (Real(8.0)*(m_rho_graupel-m_rho_snow));
          m_mcoef18 = m_rho_snow * m_rho_snow;
          m_mcoef19 = m_rho_water * m_rho_water;
          m_mcoef20 = Real(20.0) * m_circle_ratio * m_circle_ratio * m_rho_water * m_immers_b;
          m_mcoef21 = Real(4.0) / (m_dcrit_snow * m_rho_ice);
          m_mcoef22 = m_circle_ratio * m_rho_ice * amrex::Math::powi<3>(m_dcrit_snow) / Real(6.0);
          m_mcoef23 = m_circle_ratio / Real(4.0) * m_eff_ice * gamma_eval(m_speed_b_s + three);
          m_mcoef24 = m_circle_ratio / Real(4.0) * m_eff_rain * gamma_eval(m_speed_b_r + three);
          m_mcoef25 = m_circle_ratio * m_circle_ratio / Real(24.0) * m_rho_water * m_eff_rain * gamma_eval(m_speed_b_r + Real(6.0));
          m_mcoef26 = m_circle_ratio / Real(6.0) * m_rho_water;
          m_mcoef27 = gamma_eval(one + m_speed_b_i);
          m_mcoef28 = gamma_eval(Real(4.0) + m_speed_b_i) / Real(6.0);
          m_mcoef29 = Real(4.0)/three * m_circle_ratio * m_rho_water * amrex::Math::powi<3>(Real(25.0E-6));
          m_mcoef31 = m_circle_ratio * m_circle_ratio * m_eff_rain * m_rho_snow;
          m_mcoef32 = m_circle_ratio / Real(2) * m_eff_rain;
          m_mcoef34 = Real(5.0)/Real(2) + m_speed_b_r/Real(2);
          m_mcoef35 = Real(5.0)/Real(2) + m_speed_b_s/Real(2);
          m_mcoef36 = Real(5.0)/Real(2) + m_speed_b_g/Real(2);
          m_mcoef37 = Real(4.0) * m_circle_ratio * Real(1.38E-23) / (Real(6.0) * m_circle_ratio * m_aerosol_radius);
          m_mcoef38 = m_circle_ratio * m_circle_ratio / three * m_rho_water;
          m_mcoef39 = m_circle_ratio * m_circle_ratio / Real(36.0) * m_rho_water * m_immers_b;
          m_mcoef40 = m_circle_ratio / Real(6.0) * m_immers_b;
          m_mcoef41 = m_circle_ratio * m_circle_ratio * m_eff_rain * m_rho_water;

          if (m_act_scheme == 1) {
          }

          if (m_act_scheme == 2) {

            m_aer_num1 = Real(72.2E6);

            m_aer_num2 = Real(1.8E6);
          }
          m_act_scheme = 2;
          m_nuc_flag = 0;
          if (sc.moist_physics_kind == MoistureScheme::TwoMomentNoIce) {
              m_liq_flag = 1;
              m_graup_flag = 1;
          } else {
              m_liq_flag = 0;
              m_graup_flag = 0;
          }
          m_hail_flag = 0;
          Box flat_box(box); flat_box.makeSlab(2,0);

          if(run_mic_cpp) {

            FArrayBox mic_state_fab(grown_box, MicFieldIdx::IndexTotal, Chosen_Arena);
            mic_state_fab.template setVal<RunOn::Device>(0);
            auto const& mic_state_arr = mic_state_fab.array();

          ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
          {
            mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d)  = cloud_liq_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d)  = ice_mass_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = snow_mass_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d)  = rain_mass_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d)  = graup_mass_arr(i,j,k);

            mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d)  = cloud_num_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d)  = ice_num_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d)  = snow_num_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d)  = rain_num_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d)  = graup_num_arr(i,j,k);

            mic_state_arr(i,j,k,MicFieldIdx::t3d)  = pot_temp_arr(i,j,k) * exner_scratch_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) = vapor_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::pres) = pres_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::dzq)  = cell_dz_arr(i,j,k);
            mic_state_arr(i,j,k,MicFieldIdx::w3d)  = w_comp_view(i,j,k);

            mic_state_arr(i,j,k,MicFieldIdx::rain_col_1d) = Real(0);
            mic_state_arr(i,j,k,MicFieldIdx::snow_col_1d) = Real(0);
            mic_state_arr(i,j,k,MicFieldIdx::ice_col_1d) = Real(0);
          });

          ParallelFor( flat_box, [=] AMREX_GPU_DEVICE (int i, int j, int )
          {
           int active_flag=0;
           int nstep;
           int number_mode=m_number_mode;

           for (int k=klo; k<=khi; k++) {
            Real num_sub_ice;
            Real num_sub_snow;
            Real num_sub_rain;
            Real prd;
            Real pre;
            Real snow_dep;
            Real num_freeze_c;
            Real mass_freeze_c;
            Real pra;
            Real prc;
            Real pcc;
            Real num_freeze_d;
            Real mass_freeze_d;
            Real mass_freeze_r;
            Real num_freeze_r;
            Real num_accr_cloud_rain;
            Real num_rain_agg;
            Real num_snow_agg;
            Real num_autoconv;
            Real num_autoconv_rain;
            Real accr_cloud_ice;
            Real accr_ice_rain;
            Real rime_cloud_snow;
            Real num_rime_cloud_snow;
            Real rime_cloud_ice;
            Real num_rime_cloud_ice;
            Real num_accr_ice_rain;
            Real num_accr_cloud_ice;
            Real num_mult_s;
            Real num_mult_r;
            Real mass_mult_s;
            Real mass_mult_r;
            Real accr_rain_snow;
            Real num_accr_rain_snow;
            Real melt_snow;
            Real evap_melt_s;
            Real num_melt_s;
            Real num_melt_sr;
            Real freeze_rain_graup;
            Real num_freeze_rain_graup;
            Real accr_rain_ice;
            Real freeze_rain_snow;
            Real num_freeze_rain_snow;
            Real accr_ice_snow;
            Real ice_evap;
            Real snow_evap;

            Real accr_rain_graup;
            Real rime_cloud_graup;
            Real graup_from_rime;
            Real graup_from_accr;
            Real graup_dep;
            Real graup_evap;
            Real evap_melt_g;
            Real melt_graup;
            Real num_accr_rain_graup;
            Real num_rime_cloud_graup;
            Real num_snow_graup;
            Real num_graup_from_accr;
            Real num_melt_g;
            Real num_melt_gr;
            Real num_sub_graup;
            Real rime_rain_snow;
            Real num_mult_g;
            Real num_mult_rg;
            Real mass_mult_g;
            Real mass_mult_rg;

            Real kap;
            Real evs;
            Real eis;
            Real qvs;
            Real qvi;
            Real qv_over_qs_liq;
            Real qv_over_qs_ice;
            Real dv;
            Real schmidt_num;
            Real ab;
            Real abi;

            Real dum;
            Real rain_size_limit;
            Real temp_updated;
            Real qv_updated;
            Real qv_sat_updated;
            Real supersat_amt;

            Real dqsat_liq;
            Real dqsat_ice;

            Real epsi;
            Real vent_coef_s;
            Real vent_coef_r;
            Real vent_coef_g;
            Real kc2;
            Real di0;
            Real ds0;
            Real dg0;
            Real qc_after_cond;
            Real ratio;
            Real dep_total;
            Real dep_cap_factor;



            mic_state_arr(i,j,k,MicFieldIdx::cloud_num_ten) = Real(0);


            mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) = Real(3.1484E6) - Real(2370.0) * mic_state_arr(i,j,k,MicFieldIdx::t3d);
            mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) = Real(3.15E6) - Real(2370.0) * mic_state_arr(i,j,k,MicFieldIdx::t3d) + Real(0.3337E6);

            const Real CP = Real(1004.5);
            mic_state_arr(i,j,k,MicFieldIdx::cpm) = CP * (one + Real(0.887) * mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d));

            evs = std::min(Real(0.99) * mic_state_arr(i,j,k,MicFieldIdx::pres), eval_sat_vapor_pres(mic_state_arr(i,j,k,MicFieldIdx::t3d), 0, use_common_sat, saturation_formula));
            eis = std::min(Real(0.99) * mic_state_arr(i,j,k,MicFieldIdx::pres), eval_sat_vapor_pres(mic_state_arr(i,j,k,MicFieldIdx::t3d), 1, use_common_sat, saturation_formula));
            if (eis > evs) {
              eis = evs;
            }

            qvs = m_rd_over_rv * evs / (mic_state_arr(i,j,k,MicFieldIdx::pres) - evs);
            qvi = m_rd_over_rv * eis / (mic_state_arr(i,j,k,MicFieldIdx::pres) - eis);

            qv_over_qs_liq = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) / qvs;
            qv_over_qs_ice = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) / qvi;

            mic_state_arr(i,j,k,MicFieldIdx::rho) = mic_state_arr(i,j,k,MicFieldIdx::pres) / (m_R * mic_state_arr(i,j,k,MicFieldIdx::t3d));

            ds0 = three;
            di0 = three;
            dg0 = three;

            if (mic_state_arr(i,j,k,MicFieldIdx::rain_col_1d) >= Real(1.0e-10)) {
              dum = Real(1.8e5) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::rain_col_1d) * dt / (m_circle_ratio * m_rho_water * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::rho))), fourth);
              mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) += dum;
            }
            if (mic_state_arr(i,j,k,MicFieldIdx::snow_col_1d) >= Real(1.0e-10)) {
              dum = Real(3.e5) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::snow_col_1d) * dt / (m_mcoef1 * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::rho))), one / (ds0 + one));
              mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) += dum;
            }
            if (mic_state_arr(i,j,k,MicFieldIdx::ice_col_1d) >= Real(1.0e-10)) {
              dum = mic_state_arr(i,j,k,MicFieldIdx::ice_col_1d) * dt / (m_mass_c_i * std::pow(Real(80.0e-6), di0));
              mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) += dum;
            }

            if (qv_over_qs_liq < Real(0.9)) {
              if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) < Real(1.0e-8)) {
                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) < Real(1.0e-8)) {
                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) = Real(0);
              }
            }
            if (qv_over_qs_ice < Real(0.9)) {
              if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) < Real(1.0e-8)) {
                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < Real(1.0e-8)) {
                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < Real(1.0e-8)) {
                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) = Real(0);
              }
            }
            mic_state_arr(i,j,k,MicFieldIdx::xlf) = mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) - mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx);

            const Real MIN_MIX_RATIO = m_min_mix_ratio;

            if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) < MIN_MIX_RATIO) {
              mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::eff_radius_c) = Real(0);
            }
            if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) < MIN_MIX_RATIO) {
              mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::eff_radius_r) = Real(0);
            }
            if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) < MIN_MIX_RATIO) {
              mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::effi) = Real(0);
            }
            if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < MIN_MIX_RATIO) {
              mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::eff_radius_s) = Real(0);
            }
            if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < MIN_MIX_RATIO) {
              mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = Real(0);
              mic_state_arr(i,j,k,MicFieldIdx::eff_radius_g) = Real(0);
            }
            mic_state_arr(i,j,k,MicFieldIdx::rain_fall_ten) = Real(0);
            mic_state_arr(i,j,k,MicFieldIdx::ice_fall_ten) = Real(0);
            mic_state_arr(i,j,k,MicFieldIdx::snow_fall_ten) = Real(0);
            mic_state_arr(i,j,k,MicFieldIdx::cloud_fall_ten) = Real(0);
            mic_state_arr(i,j,k,MicFieldIdx::graup_fall_ten) = Real(0);

            mic_state_arr(i,j,k,MicFieldIdx::mu) = Real(1.496e-6) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::t3d), Real(1.5)) / (mic_state_arr(i,j,k,MicFieldIdx::t3d) + Real(120.0));

            dum = std::pow(m_rho_surface_air / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.54));

            mic_state_arr(i,j,k,MicFieldIdx::ain) = std::pow(m_rho_surface_air / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.35)) * m_speed_a_i;
            mic_state_arr(i,j,k,MicFieldIdx::arn) = dum * m_ar;
            mic_state_arr(i,j,k,MicFieldIdx::asn) = dum * m_speed_a_s;

            mic_state_arr(i,j,k,MicFieldIdx::acn) = m_g * m_rho_water / (Real(18.0) * mic_state_arr(i,j,k,MicFieldIdx::mu));

            mic_state_arr(i,j,k,MicFieldIdx::agn) = dum * m_speed_a_g;
            mic_state_arr(i,j,k,MicFieldIdx::ice_slope) = Real(0);

            bool skip_micro = false;
            bool skip_num_conc = false;
            if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) < MIN_MIX_RATIO && mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) < MIN_MIX_RATIO && mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < MIN_MIX_RATIO && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) < MIN_MIX_RATIO && mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < MIN_MIX_RATIO) {
              if ((mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(273.15) && qv_over_qs_ice < Real(0.999)) || (mic_state_arr(i,j,k,MicFieldIdx::t3d) >= Real(273.15) && qv_over_qs_liq < Real(0.999))) {
                skip_micro = true;
              }
            }

            if(!skip_micro) {

              kap = Real(1.414e3) * mic_state_arr(i,j,k,MicFieldIdx::mu);

            dv = Real(8.794e-5) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::t3d), Real(1.81)) / mic_state_arr(i,j,k,MicFieldIdx::pres);

            schmidt_num = mic_state_arr(i,j,k,MicFieldIdx::mu) / (mic_state_arr(i,j,k,MicFieldIdx::rho) * dv);

            dum = (m_vapor_gas_const * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::t3d)));
            dqsat_liq = mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) * qvs / dum;
            dqsat_ice = mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) * qvi / dum;
            abi = one + dqsat_ice * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
            ab = one + dqsat_liq * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);

            if (mic_state_arr(i,j,k,MicFieldIdx::t3d) >= Real(273.15)) {

              if (m_number_mode == 1) {
                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) =
                    drop_to_mix_ratio(m_drop_number, rho_fab_view(i,j,k));
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < Real(1.0e-6)) {
                mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) = mic_state_arr(i,j,k,MicFieldIdx::t3d) - mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::xlf) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = Real(0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < Real(1.0e-6)) {
                mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) = mic_state_arr(i,j,k,MicFieldIdx::t3d) - mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::xlf) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) < m_min_mix_ratio && mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) < m_min_mix_ratio && mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < Real(1.0e-8)) {
                skip_num_conc=true;
              }
              if(!skip_num_conc) {
                mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d));
                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d));
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d));
                mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d));

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_r) = std::pow(m_circle_ratio * m_rho_water * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d), one/three);
                  mic_state_arr(i,j,k,MicFieldIdx::n0r) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d)*mic_state_arr(i,j,k,MicFieldIdx::slope_r);

                  if (mic_state_arr(i,j,k,MicFieldIdx::slope_r) < m_slope_min_r) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_r) = m_slope_min_r;
                    mic_state_arr(i,j,k,MicFieldIdx::n0r) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / (m_circle_ratio * m_rho_water);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0r) / mic_state_arr(i,j,k,MicFieldIdx::slope_r);
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_r) > m_slope_max_r) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_r) = m_slope_max_r;
                    mic_state_arr(i,j,k,MicFieldIdx::n0r) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / (m_circle_ratio * m_rho_water);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0r) / mic_state_arr(i,j,k,MicFieldIdx::slope_r);
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  dum = mic_state_arr(i,j,k,MicFieldIdx::pres)/(Real(287.15)*mic_state_arr(i,j,k,MicFieldIdx::t3d));

                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = Real(0.0005714)*(mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d)/Real(1.0e6)*dum) + Real(0.2714);
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = one/(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape)*mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape)) - one;
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(2));
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(10.0));

                  Real gamma_shape_p1 = gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one);
                  Real gamma_shape_p4 = gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.0));

                  mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = std::pow((m_mcoef26 * mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) * gamma_shape_p4) / (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * gamma_shape_p1), one/three);

                  Real lambda_min = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)/Real(60.0e-6);
                  Real lambda_max = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)/Real(1.0e-6);

                  if (mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) < lambda_min) {
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = lambda_min;
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::exp(three*std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope)) + std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d)) +
                               std::log(gamma_shape_p1) - std::log(gamma_shape_p4))/ m_mcoef26;
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) > lambda_max) {
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = lambda_max;
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::exp(three*std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope)) + std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d)) +
                               std::log(gamma_shape_p1) - std::log(gamma_shape_p4))/ m_mcoef26;
                  }

                  mic_state_arr(i,j,k,MicFieldIdx::cloud_dist_coef) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / gamma_shape_p1;
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_s) = std::pow(m_mcoef1 * mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d), one/ds0);

                  mic_state_arr(i,j,k,MicFieldIdx::n0s) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::slope_s);

                  if (mic_state_arr(i,j,k,MicFieldIdx::slope_s) < m_slope_min_s) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_s) = m_slope_min_s;
                    mic_state_arr(i,j,k,MicFieldIdx::n0s) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / m_mcoef1;
                    mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0s) / mic_state_arr(i,j,k,MicFieldIdx::slope_s);
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_s) > m_slope_max_s) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_s) = m_slope_max_s;
                    mic_state_arr(i,j,k,MicFieldIdx::n0s) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / m_mcoef1;
                    mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0s) / mic_state_arr(i,j,k,MicFieldIdx::slope_s);
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_g) = std::pow(m_mcoef2 * mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d), one/dg0);

                  mic_state_arr(i,j,k,MicFieldIdx::n0g) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::slope_g);

                  if (mic_state_arr(i,j,k,MicFieldIdx::slope_g) < m_slope_min_g) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_g) = m_slope_min_g;
                    mic_state_arr(i,j,k,MicFieldIdx::n0g) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / m_mcoef2;
                    mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0g) / mic_state_arr(i,j,k,MicFieldIdx::slope_g);
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_g) > m_slope_max_g) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_g) = m_slope_max_g;
                    mic_state_arr(i,j,k,MicFieldIdx::n0g) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / m_mcoef2;
                    mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0g) / mic_state_arr(i,j,k,MicFieldIdx::slope_g);
                  }
                }
                prc = Real(0);
                num_autoconv = Real(0);
                num_autoconv_rain = Real(0);
                pra = Real(0);
                num_accr_cloud_rain = Real(0);
                num_rain_agg = Real(0);
                num_melt_s = Real(0);
                num_melt_sr = Real(0);
                evap_melt_s = Real(0);
                pcc = Real(0);
                pre = Real(0);
                num_sub_rain = Real(0);
                accr_rain_graup = Real(0);
                num_accr_rain_graup = Real(0);
                melt_snow = Real(0);
                melt_graup = Real(0);
                evap_melt_g = Real(0);
                accr_rain_snow = Real(0);
                num_accr_rain_snow = Real(0);
                num_melt_g = Real(0);
                num_melt_gr = Real(0);




                if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= Real(1.0e-6)) {
                  prc = Real(1350.0) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d), Real(2.47)) *
                    std::pow((mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d)/Real(1.0e6)*mic_state_arr(i,j,k,MicFieldIdx::rho)), -Real(1.79));

                  num_autoconv_rain = prc / m_mcoef29;
                  num_autoconv = prc / (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) / mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d));

                  num_autoconv = std::min(num_autoconv, mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / dt);
                  num_autoconv_rain = std::min(num_autoconv_rain, num_autoconv);
                }


                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(1.0e-8)) {
                  Real vel_mass_snow = mic_state_arr(i,j,k,MicFieldIdx::asn) * m_mcoef3 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), m_speed_b_s);
                  Real vel_mass_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef4 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);
                  Real vel_num_snow = mic_state_arr(i,j,k,MicFieldIdx::asn) * m_mcoef5 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), m_speed_b_s);
                  Real vel_num_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef6 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);

                  dum = std::pow(m_rho_surface_air/mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.54));
                  vel_mass_snow = std::min(vel_mass_snow, Real(1.2)*dum);
                  vel_num_snow = std::min(vel_num_snow, Real(1.2)*dum);
                  vel_mass_rain = std::min(vel_mass_rain, Real(9.1)*dum);
                  vel_num_rain = std::min(vel_num_rain, Real(9.1)*dum);


                  accr_rain_snow = m_mcoef41 * (std::sqrt(amrex::Math::powi<2>(Real(1.2)*vel_mass_rain-Real(0.95)*vel_mass_snow) +
                                                Real(0.08)*vel_mass_snow*vel_mass_rain) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                                      mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0s) / amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) *
                                      (Real(5.0)/(amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::slope_s)) +
                                       Real(2)/(amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_s))) +
                                       half_value/(mic_state_arr(i,j,k,MicFieldIdx::slope_r) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_s)))));
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= Real(1.0e-8)) {

                  Real vel_mass_graup = mic_state_arr(i,j,k,MicFieldIdx::agn) * m_mcoef7 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), m_speed_b_g);
                  Real vel_mass_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef4 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);
                  Real vel_num_graup = mic_state_arr(i,j,k,MicFieldIdx::agn) * m_mcoef8 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), m_speed_b_g);
                  Real vel_num_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef6 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);

                  dum = std::pow(m_rho_surface_air/mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.54));
                  vel_mass_graup = std::min(vel_mass_graup, Real(20.0)*dum);
                  vel_num_graup = std::min(vel_num_graup, Real(20.0)*dum);
                  vel_mass_rain = std::min(vel_mass_rain, Real(9.1)*dum);
                  vel_num_rain = std::min(vel_num_rain, Real(9.1)*dum);

                  accr_rain_graup = m_mcoef41 * (std::sqrt(amrex::Math::powi<2>(Real(1.2)*vel_mass_rain-Real(0.95)*vel_mass_graup) +
                                                Real(0.08)*vel_mass_graup*vel_mass_rain) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                                      mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0g) / amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) *
                                      (Real(5.0)/(amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::slope_g)) +
                                       Real(2)/(amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_g))) +
                                       half_value/(mic_state_arr(i,j,k,MicFieldIdx::slope_r) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_g)))));

                  dum = accr_rain_graup/Real(5.2e-7);

                  num_accr_rain_graup = m_mcoef32 * mic_state_arr(i,j,k,MicFieldIdx::rho) * (std::sqrt(Real(1.7)*amrex::Math::powi<2>(vel_num_rain-vel_num_graup) +
                                                              Real(0.3)*vel_num_rain*vel_num_graup) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0g) *
                                                    (one/(amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::slope_g)) +
                                                     one/(amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_g))) +
                                                     one/(mic_state_arr(i,j,k,MicFieldIdx::slope_r) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_g)))));
                  num_accr_rain_graup = num_accr_rain_graup - dum;
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= Real(1.0e-8)) {
                  dum = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                  pra = Real(67.0) * std::pow(dum, Real(1.15));
                  num_accr_cloud_rain = pra / (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) / mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d));
                }


                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8)) {
                  rain_size_limit = Real(300.0e-6);
                  if (one/mic_state_arr(i,j,k,MicFieldIdx::slope_r) < rain_size_limit) {
                    dum = one;
                  } else {
                    dum = Real(2) - std::exp(Real(2300.0) * (one/mic_state_arr(i,j,k,MicFieldIdx::slope_r) - rain_size_limit));
                  }
                  num_rain_agg = -Real(5.78) * dum * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                }
                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                  vent_coef_r = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::rho) * dv *
                    (m_vent_a_r/(mic_state_arr(i,j,k,MicFieldIdx::slope_r)*mic_state_arr(i,j,k,MicFieldIdx::slope_r)) +
                     m_vent_b_r * std::sqrt(mic_state_arr(i,j,k,MicFieldIdx::arn)*mic_state_arr(i,j,k,MicFieldIdx::rho)/mic_state_arr(i,j,k,MicFieldIdx::mu)) *
                     std::pow(schmidt_num, one/three) * m_mcoef9 /
                     std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_mcoef34));
                } else {
                  vent_coef_r = Real(0);
                }
                if (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) < qvs) {
                  pre = vent_coef_r * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvs) / ab;
                  pre = std::min(pre, Real(0));
                } else {
                  pre = Real(0);
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(1.0e-8)) {
                  dum = -m_cp_water/mic_state_arr(i,j,k,MicFieldIdx::xlf) * (mic_state_arr(i,j,k,MicFieldIdx::t3d) - Real(273.15)) * accr_rain_snow;

                  melt_snow = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0s) * kap * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d)) /
                    mic_state_arr(i,j,k,MicFieldIdx::xlf) * (m_vent_a_s/(mic_state_arr(i,j,k,MicFieldIdx::slope_s)*mic_state_arr(i,j,k,MicFieldIdx::slope_s)) +
                           m_vent_b_s * std::sqrt(mic_state_arr(i,j,k,MicFieldIdx::asn)*mic_state_arr(i,j,k,MicFieldIdx::rho)/mic_state_arr(i,j,k,MicFieldIdx::mu)) *
                           std::pow(schmidt_num, one/three) * m_mcoef10 /
                           std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), m_mcoef35)) + dum;

                  if (qv_over_qs_liq < one) {
                    vent_coef_s = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0s) * mic_state_arr(i,j,k,MicFieldIdx::rho) * dv *
                      (m_vent_a_s/(mic_state_arr(i,j,k,MicFieldIdx::slope_s)*mic_state_arr(i,j,k,MicFieldIdx::slope_s)) +
                       m_vent_b_s * std::sqrt(mic_state_arr(i,j,k,MicFieldIdx::asn)*mic_state_arr(i,j,k,MicFieldIdx::rho)/mic_state_arr(i,j,k,MicFieldIdx::mu)) *
                       std::pow(schmidt_num, one/three) * m_mcoef10 /
                       std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), m_mcoef35));

                    evap_melt_s = (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvs) * vent_coef_s / ab;
                    evap_melt_s = std::max(evap_melt_s, melt_snow);
                    melt_snow = melt_snow - evap_melt_s;
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= Real(1.0e-8)) {

                  dum = -m_cp_water/mic_state_arr(i,j,k,MicFieldIdx::xlf) * (mic_state_arr(i,j,k,MicFieldIdx::t3d) - Real(273.15)) * accr_rain_graup;

                  melt_graup = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0g) * kap * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d)) /
                    mic_state_arr(i,j,k,MicFieldIdx::xlf) * (m_vent_a_s/(mic_state_arr(i,j,k,MicFieldIdx::slope_g)*mic_state_arr(i,j,k,MicFieldIdx::slope_g)) +
                           m_vent_b_s * std::sqrt(mic_state_arr(i,j,k,MicFieldIdx::agn)*mic_state_arr(i,j,k,MicFieldIdx::rho)/mic_state_arr(i,j,k,MicFieldIdx::mu)) *
                           std::pow(schmidt_num, one/three) * m_mcoef11 /
                           std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), m_mcoef36)) + dum;

                  if (qv_over_qs_liq < one) {
                    vent_coef_g = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0g) * mic_state_arr(i,j,k,MicFieldIdx::rho) * dv *
                      (m_vent_a_s/(mic_state_arr(i,j,k,MicFieldIdx::slope_g)*mic_state_arr(i,j,k,MicFieldIdx::slope_g)) +
                       m_vent_b_s * std::sqrt(mic_state_arr(i,j,k,MicFieldIdx::agn)*mic_state_arr(i,j,k,MicFieldIdx::rho)/mic_state_arr(i,j,k,MicFieldIdx::mu)) *
                       std::pow(schmidt_num, one/three) * m_mcoef11 /
                       std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), m_mcoef36));

                    evap_melt_g = (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvs) * vent_coef_g / ab;
                    evap_melt_g = std::max(evap_melt_g, melt_graup);
                    melt_graup = melt_graup - evap_melt_g;
                  }
                }

                accr_rain_graup = Real(0);
                accr_rain_snow = Real(0);
                dum = (prc + pra) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  ratio = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) / dum;
                  prc = prc * ratio;
                  pra = pra * ratio;
                }

                dum = (-melt_snow - evap_melt_s + accr_rain_snow) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                  ratio = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / dum;
                  melt_snow = melt_snow * ratio;
                  evap_melt_s = evap_melt_s * ratio;
                  accr_rain_snow = accr_rain_snow * ratio;
                }

                dum = (-melt_graup - evap_melt_g + accr_rain_graup) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= m_min_mix_ratio) {
                  ratio = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / dum;
                  melt_graup = melt_graup * ratio;
                  evap_melt_g = evap_melt_g * ratio;
                  accr_rain_graup = accr_rain_graup * ratio;
                }


                dum = (-accr_rain_snow - accr_rain_graup - pre - pra - prc + melt_snow + melt_graup) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                  ratio = (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d)/dt + accr_rain_snow + accr_rain_graup + pra + prc - melt_snow - melt_graup) / (-pre);
                  pre = pre * ratio;
                }
                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten) + (-pre - evap_melt_s - evap_melt_g);

                mic_state_arr(i,j,k,MicFieldIdx::temp_ten) = mic_state_arr(i,j,k,MicFieldIdx::temp_ten) + (pre * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) +
                                                 (evap_melt_s + evap_melt_g) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) +
                                                 (melt_snow + melt_graup - accr_rain_snow - accr_rain_graup) * mic_state_arr(i,j,k,MicFieldIdx::xlf)) / mic_state_arr(i,j,k,MicFieldIdx::cpm);

                mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) + (-pra - prc);
                mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten) + (pre + pra + prc - melt_snow - melt_graup + accr_rain_snow + accr_rain_graup);
                mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) + (melt_snow + evap_melt_s - accr_rain_snow);
                mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten) + (melt_graup + evap_melt_g - accr_rain_graup);

                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_ten) + (-num_accr_cloud_rain - num_autoconv);
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) + (num_autoconv_rain + num_rain_agg - num_accr_rain_graup);


                if (pre < Real(0)) {
                  dum = pre * dt / mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                  dum = std::max(-one, dum);
                  num_sub_rain = dum * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / dt;
                }

                if (evap_melt_s + melt_snow < Real(0)) {
                  dum = (evap_melt_s + melt_snow) * dt / mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d);
                  dum = std::max(-one, dum);
                  num_melt_s = dum * mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / dt;
                }

                if (melt_snow < Real(0)) {
                  dum = melt_snow * dt / mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d);
                  dum = std::max(-one, dum);
                  num_melt_sr = dum * mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / dt;
                }

                if (evap_melt_g + melt_graup < Real(0)) {
                  dum = (evap_melt_g + melt_graup) * dt / mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d);
                  dum = std::max(-one, dum);
                  num_melt_g = dum * mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) / dt;
                }

                if (melt_graup < Real(0)) {
                  dum = melt_graup * dt / mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d);
                  dum = std::max(-one, dum);
                  num_melt_gr = dum * mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) / dt;
                }

                mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) + num_melt_s;
                mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten) + num_melt_g;
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) + (num_sub_rain - num_melt_sr - num_melt_gr);

              }
              if (enable_condensation) {
                temp_updated = mic_state_arr(i,j,k,MicFieldIdx::t3d) + dt * mic_state_arr(i,j,k,MicFieldIdx::temp_ten);
                qv_updated = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) + dt * mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten);

                dum = std::min(Real(0.99) * mic_state_arr(i,j,k,MicFieldIdx::pres), eval_sat_vapor_pres(temp_updated, 0, use_common_sat, saturation_formula));
                qv_sat_updated = m_rd_over_rv * dum / (mic_state_arr(i,j,k,MicFieldIdx::pres) - dum);
                qc_after_cond = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) + dt * mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten);
                qc_after_cond = std::max(qc_after_cond, Real(0));

                supersat_amt = qv_updated - qv_sat_updated;
                pcc = supersat_amt / (one + amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx)) * qv_sat_updated / (mic_state_arr(i,j,k,MicFieldIdx::cpm) * m_vapor_gas_const * amrex::Math::powi<2>(temp_updated))) / dt;
                if (pcc * dt + qc_after_cond < Real(0)) {
                  pcc = -qc_after_cond / dt;
                }

                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten) -= pcc;
                mic_state_arr(i,j,k,MicFieldIdx::temp_ten)  += pcc * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) += pcc;
              }
            } else {

              if (m_number_mode == 1) {
                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) =
                    drop_to_mix_ratio(m_drop_number, rho_fab_view(i,j,k));
              }

              mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d));
              mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d));
              mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d));
              mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d));
              mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = amrex::max(Real(0),mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d));

              if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::slope_r) = std::pow(m_circle_ratio * m_rho_water * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d), one/three);

                if (mic_state_arr(i,j,k,MicFieldIdx::slope_r) < m_slope_min_r) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_r) = m_slope_min_r;
                  mic_state_arr(i,j,k,MicFieldIdx::n0r) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / (m_circle_ratio * m_rho_water);
                  mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0r) / mic_state_arr(i,j,k,MicFieldIdx::slope_r);
                } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_r) > m_slope_max_r) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_r) = m_slope_max_r;
                  mic_state_arr(i,j,k,MicFieldIdx::n0r) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / (m_circle_ratio * m_rho_water);
                  mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0r) / mic_state_arr(i,j,k,MicFieldIdx::slope_r);
                } else {
                  mic_state_arr(i,j,k,MicFieldIdx::n0r) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / (m_circle_ratio * m_rho_water);
                }
              }


              if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                dum = mic_state_arr(i,j,k,MicFieldIdx::pres)/(Real(287.15)*mic_state_arr(i,j,k,MicFieldIdx::t3d));

                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = Real(0.0005714)*(mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d)/Real(1.0e6)*dum) + Real(0.2714);
                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = one/(amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape))) - one;
                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(2));
                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(10.0));

                Real gamma_shape_p1 = gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one);
                Real gamma_shape_p4 = gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.0));

                mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = std::pow((m_mcoef26 * mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) * gamma_shape_p4) / (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * gamma_shape_p1), one/three);

                Real lambda_min = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)/Real(60.0e-6);
                Real lambda_max = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)/Real(1.0e-6);

                if (mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) < lambda_min) {
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = lambda_min;
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::exp(three*std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope)) + std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d)) +
                                    std::log(gamma_shape_p1) - std::log(gamma_shape_p4))/ m_mcoef26;
                } else if (mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) > lambda_max) {
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = lambda_max;
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::exp(three*std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope)) + std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d)) +
                                    std::log(gamma_shape_p1) - std::log(gamma_shape_p4))/ m_mcoef26;
                }

                mic_state_arr(i,j,k,MicFieldIdx::cloud_dist_coef) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / gamma_shape_p1;
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::slope_s) = std::pow(m_mcoef1 * mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d), one/ds0);

                mic_state_arr(i,j,k,MicFieldIdx::n0s) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::slope_s);

                if (mic_state_arr(i,j,k,MicFieldIdx::slope_s) < m_slope_min_s) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_s) = m_slope_min_s;
                  mic_state_arr(i,j,k,MicFieldIdx::n0s) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / m_mcoef1;
                  mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0s) / mic_state_arr(i,j,k,MicFieldIdx::slope_s);
                } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_s) > m_slope_max_s) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_s) = m_slope_max_s;
                  mic_state_arr(i,j,k,MicFieldIdx::n0s) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / m_mcoef1;
                  mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0s) / mic_state_arr(i,j,k,MicFieldIdx::slope_s);
                }
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::ice_slope) = std::pow(m_mcoef12 * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d), one/three);

                mic_state_arr(i,j,k,MicFieldIdx::n0i) = mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::ice_slope);

                if (mic_state_arr(i,j,k,MicFieldIdx::ice_slope) < m_slope_min_i) {
                  mic_state_arr(i,j,k,MicFieldIdx::ice_slope) = m_slope_min_i;
                  mic_state_arr(i,j,k,MicFieldIdx::n0i) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::ice_slope), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) / m_mcoef12;
                  mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0i) / mic_state_arr(i,j,k,MicFieldIdx::ice_slope);
                } else if (mic_state_arr(i,j,k,MicFieldIdx::ice_slope) > m_slope_max_i) {
                  mic_state_arr(i,j,k,MicFieldIdx::ice_slope) = m_slope_max_i;
                  mic_state_arr(i,j,k,MicFieldIdx::n0i) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::ice_slope), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) / m_mcoef12;
                  mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0i) / mic_state_arr(i,j,k,MicFieldIdx::ice_slope);
                }
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::slope_g) = std::pow(m_mcoef2 * mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d), one/dg0);

                mic_state_arr(i,j,k,MicFieldIdx::n0g) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::slope_g);

                if (mic_state_arr(i,j,k,MicFieldIdx::slope_g) < m_slope_min_g) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_g) = m_slope_min_g;
                  mic_state_arr(i,j,k,MicFieldIdx::n0g) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / m_mcoef2;
                  mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0g) / mic_state_arr(i,j,k,MicFieldIdx::slope_g);
                } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_g) > m_slope_max_g) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_g) = m_slope_max_g;
                  mic_state_arr(i,j,k,MicFieldIdx::n0g) = std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), Real(4.0)) * mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / m_mcoef2;
                  mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0g) / mic_state_arr(i,j,k,MicFieldIdx::slope_g);
                }
              }
                mass_freeze_c = Real(0);
                num_freeze_c = Real(0);
                prc = Real(0);
                num_autoconv = Real(0);
                num_autoconv_rain = Real(0);
                num_snow_agg = Real(0);
                rime_cloud_snow = Real(0);
                num_rime_cloud_snow = Real(0);
                rime_cloud_ice = Real(0);
                num_rime_cloud_ice = Real(0);
                accr_rain_snow = Real(0);
                num_accr_rain_snow = Real(0);
                num_mult_s = Real(0);
                mass_mult_s = Real(0);
                num_mult_r = Real(0);
                mass_mult_r = Real(0);
                num_mult_g = Real(0);
                mass_mult_g = Real(0);
                num_mult_rg = Real(0);
                mass_mult_rg = Real(0);
                mass_freeze_r = Real(0);
                num_freeze_r = Real(0);
                pra = Real(0);
                num_accr_cloud_rain = Real(0);
                num_rain_agg = Real(0);
                accr_ice_rain = Real(0);
                num_accr_ice_rain = Real(0);
                accr_cloud_ice = Real(0);
                num_accr_cloud_ice = Real(0);
                num_freeze_d = Real(0);
                mass_freeze_d = Real(0);
                pcc = Real(0);
                pre = Real(0);
                prd = Real(0);
                snow_dep = Real(0);
                ice_evap = Real(0);
                snow_evap = Real(0);
                num_sub_ice = Real(0);
                num_sub_snow = Real(0);
                num_sub_rain = Real(0);
                freeze_rain_graup = Real(0);
                num_freeze_rain_graup = Real(0);
                accr_rain_ice = Real(0);
                freeze_rain_snow = Real(0);
                num_freeze_rain_snow = Real(0);
                accr_ice_snow = Real(0);

                accr_rain_graup = Real(0);
                rime_rain_snow = Real(0);
                rime_cloud_graup = Real(0);
                graup_from_rime = Real(0);
                graup_from_accr = Real(0);
                graup_dep = Real(0);
                graup_evap = Real(0);
                num_accr_rain_graup = Real(0);
                num_rime_cloud_graup = Real(0);
                num_snow_graup = Real(0);
                num_graup_from_accr = Real(0);
                num_sub_graup = Real(0);

                if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio && mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(269.15)) {
                  Real aerosol_count = std::exp(-Real(2.80) + Real(0.262) * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d))) * Real(1000.0);

                  dum = Real(7.37) * mic_state_arr(i,j,k,MicFieldIdx::t3d) / (Real(288.0) * Real(10.0) * mic_state_arr(i,j,k,MicFieldIdx::pres)) / Real(100.0);

                  Real dap = m_mcoef37 * mic_state_arr(i,j,k,MicFieldIdx::t3d) * (one + dum / m_aerosol_radius) / mic_state_arr(i,j,k,MicFieldIdx::mu);

                  mass_freeze_c = m_mcoef38 * dap * aerosol_count * std::exp(std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_dist_coef)) +
                                                             std::log(gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(5.0))) - Real(4.0) * std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope)));
                  num_freeze_c = Real(2) * m_circle_ratio * dap * aerosol_count * mic_state_arr(i,j,k,MicFieldIdx::cloud_dist_coef) *
                    gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(2)) / mic_state_arr(i,j,k,MicFieldIdx::cloud_slope);

                  mass_freeze_c = mass_freeze_c + m_mcoef39 *
                    std::exp(std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_dist_coef)) + std::log(gamma_eval(Real(7.0) + mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape))) - Real(6.0) * std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope))) *
                    (std::exp(m_immers_a * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d))) - one);

                  num_freeze_c = num_freeze_c +
                    m_mcoef40 * std::exp(std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_dist_coef)) + std::log(gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.0))) - three * std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope))) *
                    (std::exp(m_immers_a * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d))) - one);

                  num_freeze_c = std::min(num_freeze_c, mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / dt);
                }


                if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= Real(1.0e-6)) {
                  prc = Real(1350.0) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d), Real(2.47)) *
                    std::pow((mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / Real(1.0e6) * mic_state_arr(i,j,k,MicFieldIdx::rho)), -Real(1.79));

                  num_autoconv_rain = prc / m_mcoef29;
                  num_autoconv = prc / (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) / mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d));

                  num_autoconv = std::min(num_autoconv, mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / dt);
                  num_autoconv_rain = std::min(num_autoconv_rain, num_autoconv);
                }
                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(1.0e-8)) {
                  num_snow_agg = m_mcoef15 * mic_state_arr(i,j,k,MicFieldIdx::asn) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::rho), ((Real(2) + m_speed_b_s) / three)) *
                    std::pow(mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d), ((Real(2) + m_speed_b_s) / three)) *
                    std::pow((mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho)), ((Real(4.0) - m_speed_b_s) / three)) / mic_state_arr(i,j,k,MicFieldIdx::rho);
                }


                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  rime_cloud_snow = m_mcoef13 * mic_state_arr(i,j,k,MicFieldIdx::asn) * mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                    mic_state_arr(i,j,k,MicFieldIdx::n0s) / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), (m_speed_b_s + three));

                  num_rime_cloud_snow = m_mcoef13 * mic_state_arr(i,j,k,MicFieldIdx::asn) * mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                    mic_state_arr(i,j,k,MicFieldIdx::n0s) / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), (m_speed_b_s + three));
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  rime_cloud_graup = m_mcoef14 * mic_state_arr(i,j,k,MicFieldIdx::agn) * mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                    mic_state_arr(i,j,k,MicFieldIdx::n0g) / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), (m_speed_b_g + three));

                  num_rime_cloud_graup = m_mcoef14 * mic_state_arr(i,j,k,MicFieldIdx::agn) * mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                    mic_state_arr(i,j,k,MicFieldIdx::n0g) / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), (m_speed_b_g + three));
                }
                if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  if (one / mic_state_arr(i,j,k,MicFieldIdx::ice_slope) >= Real(100.0e-6)) {
                    rime_cloud_ice = m_mcoef16 * mic_state_arr(i,j,k,MicFieldIdx::ain) * mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                      mic_state_arr(i,j,k,MicFieldIdx::n0i) / std::pow(mic_state_arr(i,j,k,MicFieldIdx::ice_slope), (m_speed_b_i + three));

                    num_rime_cloud_ice = m_mcoef16 * mic_state_arr(i,j,k,MicFieldIdx::ain) * mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                      mic_state_arr(i,j,k,MicFieldIdx::n0i) / std::pow(mic_state_arr(i,j,k,MicFieldIdx::ice_slope), (m_speed_b_i + three));
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(1.0e-8)) {
                  Real vel_mass_snow = mic_state_arr(i,j,k,MicFieldIdx::asn) * m_mcoef3 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), m_speed_b_s);
                  Real vel_mass_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef4 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);
                  Real vel_num_snow = mic_state_arr(i,j,k,MicFieldIdx::asn) * m_mcoef5 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), m_speed_b_s);
                  Real vel_num_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef6 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);

                  dum = std::pow(m_rho_surface_air / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.54));
                  vel_mass_snow = std::min(vel_mass_snow, Real(1.2) * dum);
                  vel_num_snow = std::min(vel_num_snow, Real(1.2) * dum);
                  vel_mass_rain = std::min(vel_mass_rain, Real(9.1) * dum);
                  vel_num_rain = std::min(vel_num_rain, Real(9.1) * dum);

                  accr_rain_snow = m_mcoef41 * (std::sqrt(amrex::Math::powi<2>(Real(1.2) * vel_mass_rain - Real(0.95) * vel_mass_snow) +
                                                Real(0.08) * vel_mass_snow * vel_mass_rain) * mic_state_arr(i,j,k,MicFieldIdx::rho) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0s) /
                                      amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * (Real(5.0) / (amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::slope_s)) +
                                                           Real(2) / (amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_s))) +
                                                           half_value / (mic_state_arr(i,j,k,MicFieldIdx::slope_r) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_s)))));

                  num_accr_rain_snow = m_mcoef32 * mic_state_arr(i,j,k,MicFieldIdx::rho) * std::sqrt(Real(1.7) * amrex::Math::powi<2>(vel_num_rain - vel_num_snow) +
                                                             Real(0.3) * vel_num_rain * vel_num_snow) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0s) *
                    (one / (amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::slope_s)) +
                     one / (amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_s))) +
                     one / (mic_state_arr(i,j,k,MicFieldIdx::slope_r) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_s))));

                  accr_rain_snow = std::min(accr_rain_snow, mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / dt);

                  if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(0.1e-3) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(0.1e-3)) {
                    rime_rain_snow = m_mcoef31 * (std::sqrt(amrex::Math::powi<2>(Real(1.2) * vel_mass_rain - Real(0.95) * vel_mass_snow) +
                                                  Real(0.08) * vel_mass_snow * vel_mass_rain) * mic_state_arr(i,j,k,MicFieldIdx::rho) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0s) /
                                        amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_s)) * (Real(5.0) / (amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_s)) * mic_state_arr(i,j,k,MicFieldIdx::slope_r)) +
                                                             Real(2) / (amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_s)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r))) +
                                                             half_value / (mic_state_arr(i,j,k,MicFieldIdx::slope_s) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)))));
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= Real(1.0e-8)) {
                  Real vel_mass_graup = mic_state_arr(i,j,k,MicFieldIdx::agn) * m_mcoef7 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), m_speed_b_g);
                  Real vel_mass_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef4 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);
                  Real vel_num_graup = mic_state_arr(i,j,k,MicFieldIdx::agn) * m_mcoef8 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), m_speed_b_g);
                  Real vel_num_rain = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef6 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_speed_b_r);

                  dum = std::pow(m_rho_surface_air / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.54));
                  vel_mass_graup = std::min(vel_mass_graup, Real(20.0) * dum);
                  vel_num_graup = std::min(vel_num_graup, Real(20.0) * dum);
                  vel_mass_rain = std::min(vel_mass_rain, Real(9.1) * dum);
                  vel_num_rain = std::min(vel_num_rain, Real(9.1) * dum);

                  accr_rain_graup = m_mcoef41 * (std::sqrt(amrex::Math::powi<2>(Real(1.2) * vel_mass_rain - Real(0.95) * vel_mass_graup) +
                                                Real(0.08) * vel_mass_graup * vel_mass_rain) * mic_state_arr(i,j,k,MicFieldIdx::rho) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0g) /
                                      amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * (Real(5.0) / (amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::slope_g)) +
                                                           Real(2) / (amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_g))) +
                                                           half_value / (mic_state_arr(i,j,k,MicFieldIdx::slope_r) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_g)))));

                  num_accr_rain_graup = m_mcoef32 * mic_state_arr(i,j,k,MicFieldIdx::rho) * std::sqrt(Real(1.7) * amrex::Math::powi<2>(vel_num_rain - vel_num_graup) +
                                                             Real(0.3) * vel_num_rain * vel_num_graup) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::n0g) *
                    (one / (amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::slope_g)) +
                     one / (amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::slope_g))) +
                     one / (mic_state_arr(i,j,k,MicFieldIdx::slope_r) * amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_g))));

                  accr_rain_graup = std::min(accr_rain_graup, mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / dt);
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(0.1e-3)) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= Real(0.5e-3) || mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(0.1e-3)) {
                    if (rime_cloud_snow > Real(0) || accr_rain_snow > Real(0)) {
                      if (mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(270.16) && mic_state_arr(i,j,k,MicFieldIdx::t3d) > Real(265.16)) {
                        Real mult_frac = Real(0);

                        if (mic_state_arr(i,j,k,MicFieldIdx::t3d) > Real(270.16)) {
                          mult_frac = Real(0);
                        } else if (mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(270.16) && mic_state_arr(i,j,k,MicFieldIdx::t3d) > Real(268.16)) {
                          mult_frac = (Real(270.16) - mic_state_arr(i,j,k,MicFieldIdx::t3d)) / Real(2);
                        } else if (mic_state_arr(i,j,k,MicFieldIdx::t3d) >= Real(265.16) && mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(268.16)) {
                          mult_frac = (mic_state_arr(i,j,k,MicFieldIdx::t3d) - Real(265.16)) / three;
                        } else if (mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(265.16)) {
                          mult_frac = Real(0);
                        }

                        if (rime_cloud_snow > Real(0)) {
                          num_mult_s = Real(35.0e4) * rime_cloud_snow * mult_frac * Real(1000.0);
                          mass_mult_s = num_mult_s * m_mass_mult;

                          mass_mult_s = std::min(mass_mult_s, rime_cloud_snow);
                          rime_cloud_snow = rime_cloud_snow - mass_mult_s;
                        }

                        if (accr_rain_snow > Real(0)) {
                          num_mult_r = Real(35.0e4) * accr_rain_snow * mult_frac * Real(1000.0);
                          mass_mult_r = num_mult_r * m_mass_mult;

                          mass_mult_r = std::min(mass_mult_r, accr_rain_snow);
                          accr_rain_snow = accr_rain_snow - mass_mult_r;
                        }
                      }
                    }
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= Real(0.1e-3)) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= Real(0.5e-3) || mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(0.1e-3)) {
                    if (rime_cloud_graup > Real(0) || accr_rain_graup > Real(0)) {
                      if (mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(270.16) && mic_state_arr(i,j,k,MicFieldIdx::t3d) > Real(265.16)) {
                        Real mult_frac = Real(0);

                        if (mic_state_arr(i,j,k,MicFieldIdx::t3d) > Real(270.16)) {
                          mult_frac = Real(0);
                        } else if (mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(270.16) && mic_state_arr(i,j,k,MicFieldIdx::t3d) > Real(268.16)) {
                          mult_frac = (Real(270.16) - mic_state_arr(i,j,k,MicFieldIdx::t3d)) / Real(2);
                        } else if (mic_state_arr(i,j,k,MicFieldIdx::t3d) >= Real(265.16) && mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(268.16)) {
                          mult_frac = (mic_state_arr(i,j,k,MicFieldIdx::t3d) - Real(265.16)) / three;
                        } else if (mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(265.16)) {
                          mult_frac = Real(0);
                        }

                        if (rime_cloud_graup > Real(0)) {
                          num_mult_g = Real(35.0e4) * rime_cloud_graup * mult_frac * Real(1000.0);
                          mass_mult_g = num_mult_g * m_mass_mult;

                          mass_mult_g = std::min(mass_mult_g, rime_cloud_graup);
                          rime_cloud_graup = rime_cloud_graup - mass_mult_g;
                        }

                        if (accr_rain_graup > Real(0)) {
                          num_mult_rg = Real(35.0e4) * accr_rain_graup * mult_frac * Real(1000.0);
                          mass_mult_rg = num_mult_rg * m_mass_mult;

                          mass_mult_rg = std::min(mass_mult_rg, accr_rain_graup);
                          accr_rain_graup = accr_rain_graup - mass_mult_rg;
                        }
                      }
                    }
                  }
                }

                if (rime_cloud_snow > Real(0)) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(0.1e-3) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= Real(0.5e-3)) {
                    graup_from_rime = std::min(rime_cloud_snow, m_mcoef17 * dt * mic_state_arr(i,j,k,MicFieldIdx::n0s) * mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) *
                                      mic_state_arr(i,j,k,MicFieldIdx::asn) * mic_state_arr(i,j,k,MicFieldIdx::asn) /
                                      (mic_state_arr(i,j,k,MicFieldIdx::rho) * std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), (Real(2) * m_speed_b_s + Real(2)))));

                    dum = std::max(m_rho_snow / (m_rho_graupel - m_rho_snow) * graup_from_rime, Real(0));

                    num_snow_graup = dum / m_ref_mass_g * mic_state_arr(i,j,k,MicFieldIdx::rho);
                    num_snow_graup = std::min(num_snow_graup, mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / dt);

                    rime_cloud_snow = rime_cloud_snow - graup_from_rime;
                  }
                }

                if (accr_rain_snow > Real(0)) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(0.1e-3) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(0.1e-3)) {
                    dum = m_mcoef18 * amrex::Math::powi<3>(Real(4.0) / mic_state_arr(i,j,k,MicFieldIdx::slope_s)) * amrex::Math::powi<3>(Real(4.0) / mic_state_arr(i,j,k,MicFieldIdx::slope_s)) /
                      (m_mcoef18 * amrex::Math::powi<3>(Real(4.0) / mic_state_arr(i,j,k,MicFieldIdx::slope_s)) * amrex::Math::powi<3>(Real(4.0) / mic_state_arr(i,j,k,MicFieldIdx::slope_s)) +
                       m_mcoef19 * amrex::Math::powi<3>(Real(4.0) / mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * amrex::Math::powi<3>(Real(4.0) / mic_state_arr(i,j,k,MicFieldIdx::slope_r)));
                    dum = std::min(dum, Real(1));
                    dum = std::max(dum, Real(0));

                    graup_from_accr = (one - dum) * accr_rain_snow;
                    num_graup_from_accr = (one - dum) * num_accr_rain_snow;

                    num_graup_from_accr = std::min(num_graup_from_accr, mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / dt);
                    num_graup_from_accr = std::min(num_graup_from_accr, mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / dt);

                    accr_rain_snow = accr_rain_snow - graup_from_accr;
                    num_accr_rain_snow = num_accr_rain_snow - num_graup_from_accr;

                    rime_rain_snow = rime_rain_snow * (one - dum);
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(269.15) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                  mass_freeze_r = m_mcoef20 * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) * (std::exp(m_immers_a * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d))) - one) /
                    amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) / amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r));

                  num_freeze_r = m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) * m_immers_b * (std::exp(m_immers_a * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d))) - one) /
                    amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r));

                  num_freeze_r = std::min(num_freeze_r, mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / dt);
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= Real(1.0e-8)) {
                  dum = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                  pra = Real(67.0) * std::pow(dum, Real(1.15));
                  num_accr_cloud_rain = pra / (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) / mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d));
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8)) {
                  rain_size_limit = Real(300.0e-6);
                  if (one / mic_state_arr(i,j,k,MicFieldIdx::slope_r) < rain_size_limit) {
                    dum = one;
                  } else if (one / mic_state_arr(i,j,k,MicFieldIdx::slope_r) >= rain_size_limit) {
                    dum = Real(2) - std::exp(Real(2300.0) * (one / mic_state_arr(i,j,k,MicFieldIdx::slope_r) - rain_size_limit));
                  }
                  num_rain_agg = -Real(5.78) * dum * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= Real(1.0e-8) && qv_over_qs_ice >= one) {
                  num_accr_ice_rain = m_mcoef21 * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvi) * mic_state_arr(i,j,k,MicFieldIdx::rho) *
                    mic_state_arr(i,j,k,MicFieldIdx::n0i) * std::exp(-mic_state_arr(i,j,k,MicFieldIdx::ice_slope) * m_dcrit_snow) * dv / abi;
                  accr_ice_rain = m_mcoef22 * num_accr_ice_rain;
                  num_accr_ice_rain = std::min(num_accr_ice_rain, mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) / dt);
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio) {
                  accr_cloud_ice = m_mcoef23 * mic_state_arr(i,j,k,MicFieldIdx::asn) * mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::rho) * mic_state_arr(i,j,k,MicFieldIdx::n0s) /
                    std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), (m_speed_b_s + three));
                  num_accr_cloud_ice = m_mcoef23 * mic_state_arr(i,j,k,MicFieldIdx::asn) * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) *
                    mic_state_arr(i,j,k,MicFieldIdx::rho) * mic_state_arr(i,j,k,MicFieldIdx::n0s) /
                    std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), (m_speed_b_s + three));
                  num_accr_cloud_ice = std::min(num_accr_cloud_ice, mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) / dt);
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= Real(1.0e-8) && mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(273.15)) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= Real(0.1e-3)) {
                    num_freeze_rain_graup = m_mcoef24 * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::n0r)* mic_state_arr(i,j,k,MicFieldIdx::arn) /
                      std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), (m_speed_b_r + three)) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                    freeze_rain_graup = m_mcoef25 * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::arn) /
                      std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), (m_speed_b_r + three)) / amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                    accr_rain_ice = m_mcoef24 * mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::arn) /
                      std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), (m_speed_b_r + three)) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                    num_freeze_rain_graup = std::min(num_freeze_rain_graup, mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / dt);
                    num_freeze_rain_graup = std::min(num_freeze_rain_graup, mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) / dt);
                  } else {
                    num_freeze_rain_snow = m_mcoef24 * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::arn) /
                      std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), (m_speed_b_r + three)) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                    freeze_rain_snow = m_mcoef25 * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::arn) /
                      std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), (m_speed_b_r + three)) / amrex::Math::powi<3>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                    accr_ice_snow = m_mcoef24 * mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::arn) /
                      std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), (m_speed_b_r + three)) * mic_state_arr(i,j,k,MicFieldIdx::rho);
                    num_freeze_rain_snow = std::min(num_freeze_rain_snow, mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / dt);
                    num_freeze_rain_snow = std::min(num_freeze_rain_snow, mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) / dt);
                  }
                }

                if (m_nuc_flag == 0) {
                  if ((qv_over_qs_liq >= Real(0.999) && mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(265.15)) || qv_over_qs_ice >= Real(1.08)) {
                    kc2 = Real(0.005) * std::exp(Real(0.304) * (Real(273.15) - mic_state_arr(i,j,k,MicFieldIdx::t3d))) * Real(1000.0);
                    kc2 = std::min(kc2, Real(500.0e3));
                    kc2 = std::max(kc2 / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0));

                    if (kc2 > mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d)) {
                      num_freeze_d = (kc2 - mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) - mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) - mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d)) / dt;
                      mass_freeze_d = num_freeze_d * m_ref_mass_i;
                    }
                  }
                } else if (m_nuc_flag == 1) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(273.15) && qv_over_qs_ice > one) {
                    kc2 = Real(0.16) * Real(1000.0) / mic_state_arr(i,j,k,MicFieldIdx::rho);
                    if (kc2 > mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d)) {
                      num_freeze_d = (kc2 - mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) - mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) - mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d)) / dt;
                      mass_freeze_d = num_freeze_d * m_ref_mass_i;
                    }
                  }
                }

                epsi = Real(0);
                if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio) {
                  epsi = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0i) * mic_state_arr(i,j,k,MicFieldIdx::rho) * dv / (mic_state_arr(i,j,k,MicFieldIdx::ice_slope) * mic_state_arr(i,j,k,MicFieldIdx::ice_slope));
                }

                vent_coef_s = Real(0);
                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                  vent_coef_s = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0s) * mic_state_arr(i,j,k,MicFieldIdx::rho) * dv *
                    (m_vent_a_s / (mic_state_arr(i,j,k,MicFieldIdx::slope_s) * mic_state_arr(i,j,k,MicFieldIdx::slope_s)) +
                     m_vent_b_s * std::pow(mic_state_arr(i,j,k,MicFieldIdx::asn) * mic_state_arr(i,j,k,MicFieldIdx::rho) / mic_state_arr(i,j,k,MicFieldIdx::mu), half_value) *
                     std::pow(schmidt_num, (one / three)) * m_mcoef10 /
                     std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_s), m_mcoef35));
                }

                vent_coef_g = Real(0);
                if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= m_min_mix_ratio) {
                  vent_coef_g = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0g) * mic_state_arr(i,j,k,MicFieldIdx::rho) * dv *
                    (m_vent_a_s / (mic_state_arr(i,j,k,MicFieldIdx::slope_g) * mic_state_arr(i,j,k,MicFieldIdx::slope_g)) +
                     m_vent_b_s * std::pow(mic_state_arr(i,j,k,MicFieldIdx::agn) * mic_state_arr(i,j,k,MicFieldIdx::rho) / mic_state_arr(i,j,k,MicFieldIdx::mu), half_value) *
                     std::pow(schmidt_num, (one / three)) * m_mcoef11 /
                     std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_g), m_mcoef36));
                }

                vent_coef_r = Real(0);
                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                  vent_coef_r = Real(2) * m_circle_ratio * mic_state_arr(i,j,k,MicFieldIdx::n0r) * mic_state_arr(i,j,k,MicFieldIdx::rho) * dv *
                    (m_vent_a_r / (mic_state_arr(i,j,k,MicFieldIdx::slope_r) * mic_state_arr(i,j,k,MicFieldIdx::slope_r)) +
                     m_vent_b_r * std::pow(mic_state_arr(i,j,k,MicFieldIdx::arn) * mic_state_arr(i,j,k,MicFieldIdx::rho) / mic_state_arr(i,j,k,MicFieldIdx::mu), half_value) *
                     std::pow(schmidt_num, (one / three)) * m_mcoef9 /
                     std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_r), m_mcoef34));
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio) {
                  dum = (one - std::exp(-mic_state_arr(i,j,k,MicFieldIdx::ice_slope) * m_dcrit_snow) * (one + mic_state_arr(i,j,k,MicFieldIdx::ice_slope) * m_dcrit_snow));
                  prd = epsi * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvi) / abi * dum;
                } else {
                  dum = Real(0);
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                  snow_dep = vent_coef_s * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvi) / abi +
                    epsi * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvi) / abi * (one - dum);
                } else {
                  prd = prd + epsi * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvi) / abi * (one - dum);
                }

                graup_dep = vent_coef_g * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvi) / abi;

                if (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) < qvs) {
                  pre = vent_coef_r * (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvs) / ab;
                  pre = std::min(pre, Real(0));
                } else {
                  pre = Real(0);
                }

                dum = (mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) - qvi) / dt;

                dep_cap_factor = Real(0.9999);
                dep_total = prd + snow_dep + mass_freeze_d + graup_dep;

                if ((dum > Real(0) && dep_total > dum * dep_cap_factor) ||
                    (dum < Real(0) && dep_total < dum * dep_cap_factor)) {
                  mass_freeze_d = dep_cap_factor * mass_freeze_d * dum / dep_total;
                  prd = dep_cap_factor * prd * dum / dep_total;
                  snow_dep = dep_cap_factor * snow_dep * dum / dep_total;
                  graup_dep = dep_cap_factor * graup_dep * dum / dep_total;
                }

                if (prd < Real(0)) {
                  ice_evap = prd;
                  prd = Real(0);
                }
                if (snow_dep < Real(0)) {
                  snow_evap = snow_dep;
                  snow_dep = Real(0);
                }
                if (graup_dep < Real(0)) {
                  graup_evap = graup_dep;
                  graup_dep = Real(0);
                }



                if (m_liq_flag == 1) {
                  mass_freeze_c = Real(0);
                  num_freeze_c = Real(0);
                  mass_freeze_r = Real(0);
                  num_freeze_r = Real(0);
                  mass_freeze_d = Real(0);
                  num_freeze_d = Real(0);
                }

                if (m_graup_flag == 1) {
                  accr_rain_graup = Real(0);
                  rime_rain_snow = Real(0);
                  rime_cloud_graup = Real(0);
                  graup_dep = Real(0);
                  graup_evap = Real(0);
                  evap_melt_g = Real(0);
                  melt_graup = Real(0);
                  num_accr_rain_graup = Real(0);
                  num_rime_cloud_graup = Real(0);
                  num_snow_graup = Real(0);
                  num_graup_from_accr = Real(0);
                  num_sub_graup = Real(0);
                  num_melt_g = Real(0);
                  num_melt_gr = Real(0);

                  freeze_rain_snow = freeze_rain_snow + freeze_rain_graup;
                  freeze_rain_graup = Real(0);

                  accr_ice_snow = accr_ice_snow + accr_rain_ice;
                  accr_rain_ice = Real(0);
                  rime_cloud_snow = rime_cloud_snow + graup_from_rime;
                  graup_from_rime = Real(0);
                  accr_rain_snow = accr_rain_snow + graup_from_accr;
                  graup_from_accr = Real(0);
                }

                dum = (prc + pra + mass_freeze_c + rime_cloud_snow + rime_cloud_ice + mass_mult_s + rime_cloud_graup + graup_from_rime + mass_mult_g) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  ratio = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) / dum;

                  prc = prc * ratio;
                  pra = pra * ratio;
                  mass_freeze_c = mass_freeze_c * ratio;
                  rime_cloud_snow = rime_cloud_snow * ratio;
                  rime_cloud_ice = rime_cloud_ice * ratio;
                  mass_mult_s = mass_mult_s * ratio;
                  mass_mult_g = mass_mult_g * ratio;
                  rime_cloud_graup = rime_cloud_graup * ratio;
                  graup_from_rime = graup_from_rime * ratio;
                }

                dum = (-prd - mass_freeze_c + accr_ice_rain + accr_cloud_ice - mass_mult_s - mass_mult_g - mass_mult_r - mass_mult_rg
                       - mass_freeze_d + accr_rain_ice + accr_ice_snow - ice_evap - rime_cloud_ice) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio) {
                  ratio = (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) / dt + prd + mass_freeze_c + mass_mult_s + mass_mult_g + mass_mult_r + mass_mult_rg +
                                       mass_freeze_d + rime_cloud_ice) /
                    (accr_ice_rain + accr_cloud_ice + accr_rain_ice + accr_ice_snow - ice_evap);

                  accr_ice_rain = accr_ice_rain * ratio;
                  accr_cloud_ice = accr_cloud_ice * ratio;
                  accr_rain_ice = accr_rain_ice * ratio;
                  accr_ice_snow = accr_ice_snow * ratio;
                  ice_evap = ice_evap * ratio;
                }

                dum = ((accr_rain_snow - pre) + (mass_mult_r + mass_mult_rg - prc) + (mass_freeze_r - pra) +
                       freeze_rain_graup + freeze_rain_snow + graup_from_accr + accr_rain_graup) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                  ratio = (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / dt + prc + pra) /
                    (-pre + mass_mult_r + mass_mult_rg + accr_rain_snow + mass_freeze_r + freeze_rain_graup + freeze_rain_snow + graup_from_accr + accr_rain_graup);

                  pre = pre * ratio;
                  accr_rain_snow = accr_rain_snow * ratio;
                  mass_mult_r = mass_mult_r * ratio;
                  mass_mult_rg = mass_mult_rg * ratio;
                  mass_freeze_r = mass_freeze_r * ratio;
                  freeze_rain_graup = freeze_rain_graup * ratio;
                  freeze_rain_snow = freeze_rain_snow * ratio;
                  graup_from_accr = graup_from_accr * ratio;
                  accr_rain_graup = accr_rain_graup * ratio;
                }

                if (m_graup_flag == 0) {
                  dum = (-snow_dep - rime_cloud_snow - accr_cloud_ice - accr_ice_rain - accr_rain_snow - snow_evap + rime_rain_snow - freeze_rain_snow - accr_ice_snow) * dt;

                  if (dum > mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                    ratio = (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / dt + snow_dep + rime_cloud_snow + accr_cloud_ice + accr_ice_rain + accr_rain_snow + freeze_rain_snow + accr_ice_snow) /
                      (-snow_evap + rime_rain_snow);

                    snow_evap = snow_evap * ratio;
                    rime_rain_snow = rime_rain_snow * ratio;
                  }
                } else if (m_graup_flag == 1) {
                  dum = (-snow_dep - rime_cloud_snow - accr_cloud_ice - accr_ice_rain - accr_rain_snow - snow_evap + rime_rain_snow - freeze_rain_snow - accr_ice_snow - mass_freeze_r) * dt;

                  if (dum > mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                    ratio = (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / dt + snow_dep + rime_cloud_snow + accr_cloud_ice + accr_ice_rain + accr_rain_snow + freeze_rain_snow + accr_ice_snow + mass_freeze_r) /
                      (-snow_evap + rime_rain_snow);

                    snow_evap = snow_evap * ratio;
                    rime_rain_snow = rime_rain_snow * ratio;
                  }
                }

                dum = (-rime_cloud_graup - accr_rain_graup - graup_from_rime - graup_from_accr - graup_dep - mass_freeze_r - graup_evap - freeze_rain_graup - accr_rain_ice - rime_rain_snow) * dt;

                if (dum > mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) && mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= m_min_mix_ratio) {
                  ratio = (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / dt + rime_cloud_graup + accr_rain_graup + graup_from_rime + graup_from_accr + graup_dep + mass_freeze_r + rime_rain_snow +
                                       freeze_rain_graup + accr_rain_ice) / (-graup_evap);

                  graup_evap = graup_evap * ratio;
                }

                mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten) + (-pre - prd - snow_dep - mass_freeze_d - ice_evap - snow_evap - graup_dep - graup_evap);

                mic_state_arr(i,j,k,MicFieldIdx::temp_ten) = mic_state_arr(i,j,k,MicFieldIdx::temp_ten) + (pre * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) +
                                                 (prd + snow_dep + mass_freeze_d + ice_evap + snow_evap + graup_dep + graup_evap) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) +
                                                 (rime_cloud_snow + rime_cloud_ice + mass_freeze_c + mass_freeze_r + mass_mult_s + mass_mult_g + mass_mult_r + mass_mult_rg + accr_rain_snow +
                                                  rime_cloud_graup + accr_rain_graup + graup_from_rime + graup_from_accr + freeze_rain_graup + freeze_rain_snow) * mic_state_arr(i,j,k,MicFieldIdx::xlf)) / mic_state_arr(i,j,k,MicFieldIdx::cpm);

                mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) +
                  (-pra - prc - mass_freeze_c + pcc -
                   rime_cloud_snow - rime_cloud_ice - mass_mult_s - mass_mult_g - rime_cloud_graup - graup_from_rime);

                mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten) +
                  (prd + ice_evap + rime_cloud_ice + mass_freeze_c - accr_ice_rain -
                   accr_cloud_ice + mass_mult_s + mass_mult_g + mass_mult_r + mass_mult_rg + mass_freeze_d - accr_rain_ice - accr_ice_snow);

                mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten) +
                  (pre + pra + prc - accr_rain_snow - mass_freeze_r - mass_mult_r - mass_mult_rg -
                   freeze_rain_graup - freeze_rain_snow - accr_rain_graup - graup_from_accr);
                if (m_graup_flag == 0) {
                  mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) +
                    (accr_cloud_ice + rime_cloud_snow + snow_dep + accr_rain_snow + accr_ice_rain + snow_evap - rime_rain_snow + freeze_rain_snow + accr_ice_snow);

                  mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) + (num_snow_agg + num_accr_ice_rain - num_snow_graup - num_graup_from_accr + num_freeze_rain_snow);

                  mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten) + (accr_rain_graup + rime_cloud_graup + graup_from_rime + graup_from_accr +
                                                     graup_dep + graup_evap + mass_freeze_r + freeze_rain_graup + accr_rain_ice + rime_rain_snow);

                  mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten) + (num_snow_graup + num_graup_from_accr + num_freeze_r + num_freeze_rain_graup);
                } else if (m_graup_flag == 1) {
                  mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) +
                    (accr_cloud_ice + rime_cloud_snow + snow_dep + accr_rain_snow + accr_ice_rain + snow_evap - rime_rain_snow + freeze_rain_snow + accr_ice_snow + mass_freeze_r);

                  mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) + (num_snow_agg + num_accr_ice_rain - num_snow_graup - num_graup_from_accr + num_freeze_rain_snow + num_freeze_r);
                }

                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_ten) + (-num_freeze_c - num_rime_cloud_snow -
                                                   num_accr_cloud_rain - num_autoconv - num_rime_cloud_ice - num_rime_cloud_graup);

                mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten) +
                  (num_freeze_c - num_accr_ice_rain - num_accr_cloud_ice + num_mult_s + num_mult_g + num_mult_r + num_mult_rg +
                   num_freeze_d - num_freeze_rain_graup - num_freeze_rain_snow);

                mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) + (num_autoconv_rain - num_accr_rain_snow - num_freeze_r +
                                                   num_rain_agg - num_freeze_rain_graup - num_freeze_rain_snow - num_accr_rain_graup - num_graup_from_accr);


                if (enable_condensation) {
                  temp_updated = mic_state_arr(i,j,k,MicFieldIdx::t3d) + dt * mic_state_arr(i,j,k,MicFieldIdx::temp_ten);
                  qv_updated = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) + dt * mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten);

                  dum = std::min(Real(0.99) * mic_state_arr(i,j,k,MicFieldIdx::pres), eval_sat_vapor_pres(temp_updated, 0, use_common_sat, saturation_formula));
                  qv_sat_updated = m_rd_over_rv * dum / (mic_state_arr(i,j,k,MicFieldIdx::pres) - dum);

                  qc_after_cond = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) + dt * mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten);
                  qc_after_cond = std::max(qc_after_cond, Real(0));

                  supersat_amt = qv_updated - qv_sat_updated;

                  pcc = supersat_amt / (one + amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx)) * qv_sat_updated / (mic_state_arr(i,j,k,MicFieldIdx::cpm) * m_vapor_gas_const * amrex::Math::powi<2>(temp_updated))) / dt;

                  if (pcc * dt + qc_after_cond < Real(0)) {
                    pcc = -qc_after_cond / dt;
                  }

                  mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten) - pcc;
                  mic_state_arr(i,j,k,MicFieldIdx::temp_ten) = mic_state_arr(i,j,k,MicFieldIdx::temp_ten) + pcc * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) + pcc;
                }
                if (ice_evap < Real(0)) {
                  dum = ice_evap * dt / mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d);
                  dum = std::max(-one, dum);
                  num_sub_ice = dum * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) / dt;
                }

                if (snow_evap < Real(0)) {
                  dum = snow_evap * dt / mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d);
                  dum = std::max(-one, dum);
                  num_sub_snow = dum * mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / dt;
                }

                if (pre < Real(0)) {
                  dum = pre * dt / mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                  dum = std::max(-one, dum);
                  num_sub_rain = dum * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / dt;
                }

                if (graup_evap < Real(0)) {
                  dum = graup_evap * dt / mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d);
                  dum = std::max(-one, dum);
                  num_sub_graup = dum * mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) / dt;
                }

                mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten) + num_sub_ice;
                mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) + num_sub_snow;
                mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten) + num_sub_graup;
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) + num_sub_rain;
            }
            active_flag = 1;
            }
            }

            for(int k=klo; k<=khi; k++) {
                mic_state_arr(i,j,k,MicFieldIdx::rainfall_rt) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::snow_rate) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::snow_part) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::graupel_part) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::rain_only_part) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::snow_only_part) = Real(0);
            }

            nstep = 1;

            if (precip_inflow_view && precip_inflow_view(i,j,khi+1,SedimentSpecies::NumComps) > Real(0.5)) {
                const Real fac = one / (mic_state_arr(i,j,khi,MicFieldIdx::rho) * mic_state_arr(i,j,khi,MicFieldIdx::dzq) * dt);
                mic_state_arr(i,j,khi,MicFieldIdx::cloud_mass_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::qc) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::ice_mass_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::qi) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::rain_mass_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::qr) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::snow_mass_ten) += precip_inflow_view(i,j,khi+1,SedimentSpecies::qs) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::graup_mass_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::qg) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::cloud_num_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::nc) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::ice_num_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::ni) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::rain_num_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::nr) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::snow_num_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::ns) * fac;
                mic_state_arr(i,j,khi,MicFieldIdx::graup_num_ten)  += precip_inflow_view(i,j,khi+1,SedimentSpecies::ng) * fac;
                for (int n = 0; n < SedimentSpecies::NumComps; ++n) {
                    sed_down_arr(i,j,khi+1,n) += precip_inflow_view(i,j,khi+1,n);
                }
                active_flag = 1;
            }

            if (active_flag != 0) {
            for(int k=khi; k>=klo; k--) {

              Real dum;

              Real di0;
              Real ds0;
              Real dg0;
              Real slope_max_loc;
              Real slope_min_loc;

              ds0 = three;
              di0 = three;
              dg0 = three;

              mic_state_arr(i,j,k,MicFieldIdx::qi_updated) = mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::qs_updated) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::qr_updated) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::ni_updated) = mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::ns_updated) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::nr_updated) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::qc_updated) = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::nc_updated) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::cloud_num_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::qg_updated) = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten) * dt;
              mic_state_arr(i,j,k,MicFieldIdx::ng_updated) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten) * dt;

              if (number_mode == 1) {
                mic_state_arr(i,j,k,MicFieldIdx::nc_updated) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d);
              }

              mic_state_arr(i,j,k,MicFieldIdx::ni_updated) = amrex::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::ni_updated));
              mic_state_arr(i,j,k,MicFieldIdx::ns_updated) = amrex::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::ns_updated));
              mic_state_arr(i,j,k,MicFieldIdx::nc_updated) = amrex::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::nc_updated));
              mic_state_arr(i,j,k,MicFieldIdx::nr_updated) = amrex::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::nr_updated));
              mic_state_arr(i,j,k,MicFieldIdx::ng_updated) = amrex::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::ng_updated));

              if (mic_state_arr(i,j,k,MicFieldIdx::qi_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_i) = std::pow(m_mcoef12 * mic_state_arr(i,j,k,MicFieldIdx::ni_updated) / mic_state_arr(i,j,k,MicFieldIdx::qi_updated), one/di0);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_i) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_i), m_slope_min_i);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_i) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_i), m_slope_max_i);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qr_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_r) = std::pow(m_circle_ratio * m_rho_water * mic_state_arr(i,j,k,MicFieldIdx::nr_updated) / mic_state_arr(i,j,k,MicFieldIdx::qr_updated), one/three);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_r) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_r), m_slope_min_r);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_r) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_r), m_slope_max_r);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qc_updated) >= m_min_mix_ratio) {
                dum = mic_state_arr(i,j,k,MicFieldIdx::pres) / (Real(287.15) * mic_state_arr(i,j,k,MicFieldIdx::t3d));
                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = Real(0.0005714) * (mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / Real(1.0e6) * dum) + Real(0.2714);
                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = one / (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) * mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape)) - one;
                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(2));
                mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(10.0));

                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_c) = std::pow(m_mcoef26 * mic_state_arr(i,j,k,MicFieldIdx::nc_updated) * gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.0)) /
                                        (mic_state_arr(i,j,k,MicFieldIdx::qc_updated) * gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)), one/three);
                slope_min_loc = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one) / Real(60.0e-6);
                slope_max_loc = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one) / Real(1.0e-6);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_c) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_c), slope_min_loc);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_c) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_c), slope_max_loc);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qs_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_s) = std::pow(m_mcoef1 * mic_state_arr(i,j,k,MicFieldIdx::ns_updated) / mic_state_arr(i,j,k,MicFieldIdx::qs_updated), one/ds0);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_s) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_s), m_slope_min_s);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_s) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_s), m_slope_max_s);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qg_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_g) = std::pow(m_mcoef2 * mic_state_arr(i,j,k,MicFieldIdx::ng_updated) / mic_state_arr(i,j,k,MicFieldIdx::qg_updated), one/dg0);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_g) = amrex::max(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_g), m_slope_min_g);
                mic_state_arr(i,j,k,MicFieldIdx::slope_adj_g) = amrex::min(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_g), m_slope_max_g);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qc_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::unc) = mic_state_arr(i,j,k,MicFieldIdx::acn) * gamma_eval(one + m_bc + mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape)) /
                             (std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_c), m_bc) * gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one));
                mic_state_arr(i,j,k,MicFieldIdx::umc) = mic_state_arr(i,j,k,MicFieldIdx::acn) * gamma_eval(Real(4.) + m_bc + mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape)) /
                             (std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_c), m_bc) * gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.)));
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::umc) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::unc) = Real(0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qi_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::uni) = mic_state_arr(i,j,k,MicFieldIdx::ain) * m_mcoef27 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_i), m_speed_b_i);
                mic_state_arr(i,j,k,MicFieldIdx::umi) = mic_state_arr(i,j,k,MicFieldIdx::ain) * m_mcoef28 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_i), m_speed_b_i);
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::umi) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::uni) = Real(0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qr_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::unr) = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef6 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_r), m_speed_b_r);
                mic_state_arr(i,j,k,MicFieldIdx::umr) = mic_state_arr(i,j,k,MicFieldIdx::arn) * m_mcoef4 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_r), m_speed_b_r);
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::umr) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::unr) = Real(0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qs_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::ums) = mic_state_arr(i,j,k,MicFieldIdx::asn) * m_mcoef3 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_s), m_speed_b_s);
                mic_state_arr(i,j,k,MicFieldIdx::uns) = mic_state_arr(i,j,k,MicFieldIdx::asn) * m_mcoef5 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_s), m_speed_b_s);
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::ums) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::uns) = Real(0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::qg_updated) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::umg) = mic_state_arr(i,j,k,MicFieldIdx::agn) * m_mcoef7 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_g), m_speed_b_g);
                mic_state_arr(i,j,k,MicFieldIdx::ung) = mic_state_arr(i,j,k,MicFieldIdx::agn) * m_mcoef8 / std::pow(mic_state_arr(i,j,k,MicFieldIdx::slope_adj_g), m_speed_b_g);
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::umg) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::ung) = Real(0);
              }

              dum = std::pow(m_rho_surface_air / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.54));
              mic_state_arr(i,j,k,MicFieldIdx::ums) = std::min(mic_state_arr(i,j,k,MicFieldIdx::ums), Real(1.2) * dum);
              mic_state_arr(i,j,k,MicFieldIdx::uns) = std::min(mic_state_arr(i,j,k,MicFieldIdx::uns), Real(1.2) * dum);

              mic_state_arr(i,j,k,MicFieldIdx::umi) = std::min(mic_state_arr(i,j,k,MicFieldIdx::umi), Real(1.2) * std::pow(m_rho_surface_air / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.35)));
              mic_state_arr(i,j,k,MicFieldIdx::uni) = std::min(mic_state_arr(i,j,k,MicFieldIdx::uni), Real(1.2) * std::pow(m_rho_surface_air / mic_state_arr(i,j,k,MicFieldIdx::rho), Real(0.35)));
              mic_state_arr(i,j,k,MicFieldIdx::umr) = std::min(mic_state_arr(i,j,k,MicFieldIdx::umr), Real(9.1) * dum);
              mic_state_arr(i,j,k,MicFieldIdx::unr) = std::min(mic_state_arr(i,j,k,MicFieldIdx::unr), Real(9.1) * dum);
              mic_state_arr(i,j,k,MicFieldIdx::umg) = std::min(mic_state_arr(i,j,k,MicFieldIdx::umg), Real(20.) * dum);
              mic_state_arr(i,j,k,MicFieldIdx::ung) = std::min(mic_state_arr(i,j,k,MicFieldIdx::ung), Real(20.) * dum);

              mic_state_arr(i,j,k,MicFieldIdx::fr) = mic_state_arr(i,j,k,MicFieldIdx::umr);
              mic_state_arr(i,j,k,MicFieldIdx::fi) = mic_state_arr(i,j,k,MicFieldIdx::umi);
              mic_state_arr(i,j,k,MicFieldIdx::fni) = mic_state_arr(i,j,k,MicFieldIdx::uni);
              mic_state_arr(i,j,k,MicFieldIdx::fs) = mic_state_arr(i,j,k,MicFieldIdx::ums);
              mic_state_arr(i,j,k,MicFieldIdx::fns) = mic_state_arr(i,j,k,MicFieldIdx::uns);
              mic_state_arr(i,j,k,MicFieldIdx::fnr) = mic_state_arr(i,j,k,MicFieldIdx::unr);
              mic_state_arr(i,j,k,MicFieldIdx::fc) = mic_state_arr(i,j,k,MicFieldIdx::umc);
              mic_state_arr(i,j,k,MicFieldIdx::fnc) = mic_state_arr(i,j,k,MicFieldIdx::unc);
              mic_state_arr(i,j,k,MicFieldIdx::fg) = mic_state_arr(i,j,k,MicFieldIdx::umg);
              mic_state_arr(i,j,k,MicFieldIdx::fng) = mic_state_arr(i,j,k,MicFieldIdx::ung);

              if (mic_state_arr(i,j,k,MicFieldIdx::fr) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fr) = mic_state_arr(i,j,k+1,MicFieldIdx::fr);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fi) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fi) = mic_state_arr(i,j,k+1,MicFieldIdx::fi);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fni) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fni) = mic_state_arr(i,j,k+1,MicFieldIdx::fni);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fs) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fs) = mic_state_arr(i,j,k+1,MicFieldIdx::fs);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fns) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fns) = mic_state_arr(i,j,k+1,MicFieldIdx::fns);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fnr) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fnr) = mic_state_arr(i,j,k+1,MicFieldIdx::fnr);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fc) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fc) = mic_state_arr(i,j,k+1,MicFieldIdx::fc);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fnc) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fnc) = mic_state_arr(i,j,k+1,MicFieldIdx::fnc);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fg) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fg) = mic_state_arr(i,j,k+1,MicFieldIdx::fg);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::fng) < Real(1.e-10)) {
                mic_state_arr(i,j,k,MicFieldIdx::fng) = mic_state_arr(i,j,k+1,MicFieldIdx::fng);
              }

              mic_state_arr(i,j,k,MicFieldIdx::max_fall_rate) = std::max({mic_state_arr(i,j,k,MicFieldIdx::fr), mic_state_arr(i,j,k,MicFieldIdx::fi), mic_state_arr(i,j,k,MicFieldIdx::fs), mic_state_arr(i,j,k,MicFieldIdx::fc),
                  mic_state_arr(i,j,k,MicFieldIdx::fni), mic_state_arr(i,j,k,MicFieldIdx::fnr), mic_state_arr(i,j,k,MicFieldIdx::fns), mic_state_arr(i,j,k,MicFieldIdx::fnc),
                  mic_state_arr(i,j,k,MicFieldIdx::fg), mic_state_arr(i,j,k,MicFieldIdx::fng)});

              nstep = std::max(static_cast<int>(mic_state_arr(i,j,k,MicFieldIdx::max_fall_rate) * dt / mic_state_arr(i,j,k,MicFieldIdx::dzq) + one), nstep);
              mic_state_arr(i,j,k,MicFieldIdx::qr_updated) = mic_state_arr(i,j,k,MicFieldIdx::qr_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::qi_updated) = mic_state_arr(i,j,k,MicFieldIdx::qi_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::ni_updated) = mic_state_arr(i,j,k,MicFieldIdx::ni_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::qs_updated) = mic_state_arr(i,j,k,MicFieldIdx::qs_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::ns_updated) = mic_state_arr(i,j,k,MicFieldIdx::ns_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::nr_updated) = mic_state_arr(i,j,k,MicFieldIdx::nr_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::qc_updated) = mic_state_arr(i,j,k,MicFieldIdx::qc_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::nc_updated) = mic_state_arr(i,j,k,MicFieldIdx::nc_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::qg_updated) = mic_state_arr(i,j,k,MicFieldIdx::qg_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
              mic_state_arr(i,j,k,MicFieldIdx::ng_updated) = mic_state_arr(i,j,k,MicFieldIdx::ng_updated) * mic_state_arr(i,j,k,MicFieldIdx::rho);
            }

            for (int n = 1; n <= nstep; n++) {
              for (int k = klo; k <= khi; k++) {
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_r) = mic_state_arr(i,j,k,MicFieldIdx::fr) * mic_state_arr(i,j,k,MicFieldIdx::qr_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_i) = mic_state_arr(i,j,k,MicFieldIdx::fi) * mic_state_arr(i,j,k,MicFieldIdx::qi_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ni) = mic_state_arr(i,j,k,MicFieldIdx::fni) * mic_state_arr(i,j,k,MicFieldIdx::ni_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_s) = mic_state_arr(i,j,k,MicFieldIdx::fs) * mic_state_arr(i,j,k,MicFieldIdx::qs_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ns) = mic_state_arr(i,j,k,MicFieldIdx::fns) * mic_state_arr(i,j,k,MicFieldIdx::ns_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nr) = mic_state_arr(i,j,k,MicFieldIdx::fnr) * mic_state_arr(i,j,k,MicFieldIdx::nr_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_c) = mic_state_arr(i,j,k,MicFieldIdx::fc) * mic_state_arr(i,j,k,MicFieldIdx::qc_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nc) = mic_state_arr(i,j,k,MicFieldIdx::fnc) * mic_state_arr(i,j,k,MicFieldIdx::nc_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_g) = mic_state_arr(i,j,k,MicFieldIdx::fg) * mic_state_arr(i,j,k,MicFieldIdx::qg_updated);
                mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ng) = mic_state_arr(i,j,k,MicFieldIdx::fng) * mic_state_arr(i,j,k,MicFieldIdx::ng_updated);

                const Real subinterval_duration = dt / nstep;
                sed_down_arr(i,j,k,SedimentSpecies::qc) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_c)  * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::qi) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_i)  * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::qr) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_r)  * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::qs) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_s)  * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::qg) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_g)  * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::nc) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nc) * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::ni) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ni) * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::nr) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nr) * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::ns) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ns) * subinterval_duration;
                sed_down_arr(i,j,k,SedimentSpecies::ng) += mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ng) * subinterval_duration;
              }

              int k = khi;

              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_r) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_r) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_i) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_i) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_ni) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ni) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_s) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_s) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_ns) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ns) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_nr) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nr) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_c) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_c) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_nc) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nc) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_g) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_g) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
              mic_state_arr(i,j,k,MicFieldIdx::fall_tend_ng) = mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ng) / mic_state_arr(i,j,k,MicFieldIdx::dzq);

              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_r, MicFieldIdx::rain_fall_ten, MicFieldIdx::qr_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_i, MicFieldIdx::ice_fall_ten, MicFieldIdx::qi_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_ni, MicFieldIdx::ice_num_ten, MicFieldIdx::ni_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_s, MicFieldIdx::snow_fall_ten, MicFieldIdx::qs_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_ns, MicFieldIdx::snow_num_ten, MicFieldIdx::ns_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_nr, MicFieldIdx::rain_num_ten, MicFieldIdx::nr_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_c, MicFieldIdx::cloud_fall_ten, MicFieldIdx::qc_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_nc, MicFieldIdx::cloud_num_ten, MicFieldIdx::nc_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_g, MicFieldIdx::graup_fall_ten, MicFieldIdx::qg_updated, dt, nstep);
              remove_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_ng, MicFieldIdx::graup_num_ten, MicFieldIdx::ng_updated, dt, nstep);

              for (k = khi-1; k >= klo; k--) {
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_r) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_r) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_r)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_i) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_i) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_i)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_ni) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_ni) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ni)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_s) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_s) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_s)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_ns) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_ns) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ns)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_nr) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_nr) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nr)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_c) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_c) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_c)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_nc) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_nc) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_nc)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_g) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_g) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_g)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);
                mic_state_arr(i,j,k,MicFieldIdx::fall_tend_ng) = (mic_state_arr(i,j,k+1,MicFieldIdx::fall_flux_ng) - mic_state_arr(i,j,k,MicFieldIdx::fall_flux_ng)) / mic_state_arr(i,j,k,MicFieldIdx::dzq);

                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_r, MicFieldIdx::rain_fall_ten, MicFieldIdx::qr_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_i, MicFieldIdx::ice_fall_ten, MicFieldIdx::qi_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_ni, MicFieldIdx::ice_num_ten, MicFieldIdx::ni_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_s, MicFieldIdx::snow_fall_ten, MicFieldIdx::qs_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_ns, MicFieldIdx::snow_num_ten, MicFieldIdx::ns_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_nr, MicFieldIdx::rain_num_ten, MicFieldIdx::nr_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_c, MicFieldIdx::cloud_fall_ten, MicFieldIdx::qc_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_nc, MicFieldIdx::cloud_num_ten, MicFieldIdx::nc_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_g, MicFieldIdx::graup_fall_ten, MicFieldIdx::qg_updated, dt, nstep);
                deposit_fall_tendency(mic_state_arr, i, j, k, MicFieldIdx::fall_tend_ng, MicFieldIdx::graup_num_ten, MicFieldIdx::ng_updated, dt, nstep);
              }
              int kts=klo;
              mic_state_arr(i,j,klo,MicFieldIdx::rainfall_rt) += (mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_r) + mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_c) + mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_s) +
                         mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_i) + mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_g)) * dt / nstep;
              mic_state_arr(i,j,klo,MicFieldIdx::snow_rate) += (mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_s) + mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_i) + mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_g)) * dt / nstep;

              mic_state_arr(i,j,klo,MicFieldIdx::snow_part) += (mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_i) + mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_s)) * dt / nstep;
              mic_state_arr(i,j,klo,MicFieldIdx::graupel_part) += mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_g) * dt / nstep;
              mic_state_arr(i,j,klo,MicFieldIdx::rain_only_part) += mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_r) * dt / nstep;
              mic_state_arr(i,j,klo,MicFieldIdx::snow_only_part) += mic_state_arr(i,j,kts,MicFieldIdx::fall_flux_s) * dt / nstep;
            }

            for(int k=klo; k<=khi; k++) {
              Real evs;
              Real eis;
              Real qvs;
              Real qvi;
              Real qv_over_qs_liq;
              Real qv_over_qs_ice;

              mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten) + mic_state_arr(i,j,k,MicFieldIdx::rain_fall_ten);
              mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten) + mic_state_arr(i,j,k,MicFieldIdx::ice_fall_ten);
              mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten) + mic_state_arr(i,j,k,MicFieldIdx::cloud_fall_ten);
              mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten) + mic_state_arr(i,j,k,MicFieldIdx::graup_fall_ten);
              mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) + mic_state_arr(i,j,k,MicFieldIdx::snow_fall_ten);
              if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio && mic_state_arr(i,j,k,MicFieldIdx::t3d) < Real(273.15) && mic_state_arr(i,j,k,MicFieldIdx::ice_slope) >= Real(1.e-10)) {
                if (one/mic_state_arr(i,j,k,MicFieldIdx::ice_slope) >= Real(2)*m_dcrit_snow) {
                  mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten) + mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d)/dt + mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten);
                  mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten) + mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d)/dt + mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten);
                  mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten) = -mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d)/dt;
                  mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten) = -mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d)/dt;
                }
              }

              mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::ice_mass_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_mass_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_mass_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::cloud_num_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::ice_num_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::snow_num_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_num_ten)*dt;
              if (m_graup_flag == 0) {
                mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_mass_ten)*dt;
                mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::graup_num_ten)*dt;
              }

              mic_state_arr(i,j,k,MicFieldIdx::t3d) = mic_state_arr(i,j,k,MicFieldIdx::t3d) + mic_state_arr(i,j,k,MicFieldIdx::temp_ten)*dt;
              mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_ten)*dt;
              evs = std::min(Real(0.99) * mic_state_arr(i,j,k,MicFieldIdx::pres), eval_sat_vapor_pres(mic_state_arr(i,j,k,MicFieldIdx::t3d), 0, use_common_sat, saturation_formula));
              eis = std::min(Real(0.99) * mic_state_arr(i,j,k,MicFieldIdx::pres), eval_sat_vapor_pres(mic_state_arr(i,j,k,MicFieldIdx::t3d), 1, use_common_sat, saturation_formula));

              if (eis > evs) {
                eis = evs;
              }

              qvs = m_rd_over_rv * evs / (mic_state_arr(i,j,k,MicFieldIdx::pres) - evs);
              qvi = m_rd_over_rv * eis / (mic_state_arr(i,j,k,MicFieldIdx::pres) - eis);

              qv_over_qs_liq = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) / qvs;
              qv_over_qs_ice = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) / qvi;
              if (qv_over_qs_liq < Real(0.9)) {
                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) < Real(1.0e-8)) {
                  mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                  mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                  mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = Real(0);
                }
                if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) < Real(1.0e-8)) {
                  mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d);
                  mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_vap_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) = Real(0);
                }
              }
              if (qv_over_qs_ice < Real(0.9)) {
                if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) < Real(1.0e-8)) {
                  mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d);
                  mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                  mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) = Real(0);
                }
                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < Real(1.0e-8)) {
                  mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d);
                  mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                  mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = Real(0);
                }
                if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < Real(1.0e-8)) {
                  mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d) += mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d);
                  mic_state_arr(i,j,k,MicFieldIdx::t3d) -= mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::lat_sub_idx) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                  mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) = Real(0);
                }
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) < m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_c) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) < m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_r) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) < m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::effi) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_s) = Real(0);
              }
              if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_g) = Real(0);
              }
              if (!(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) < m_min_mix_ratio &&
                    mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) < m_min_mix_ratio &&
                    mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) < m_min_mix_ratio &&
                    mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) < m_min_mix_ratio &&
                    mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) < m_min_mix_ratio)) {

              if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio && mic_state_arr(i,j,k,MicFieldIdx::t3d) >= Real(273.15)) {
                mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d);
                mic_state_arr(i,j,k,MicFieldIdx::t3d) = mic_state_arr(i,j,k,MicFieldIdx::t3d) - mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::xlf) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) = Real(0);
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d);
                mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = Real(0);
              }
              if ((m_liq_flag != 1)) {

                if (mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(233.15) && mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d);
                  mic_state_arr(i,j,k,MicFieldIdx::t3d) = mic_state_arr(i,j,k,MicFieldIdx::t3d) + mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::xlf) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) = Real(0);
                  mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d);
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = Real(0);
                }
                if (m_graup_flag == 0) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(233.15) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                    mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                    mic_state_arr(i,j,k,MicFieldIdx::t3d) = mic_state_arr(i,j,k,MicFieldIdx::t3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::xlf) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = Real(0);
                    mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = Real(0);
                  }
                } else if (m_graup_flag == 1) {
                  if (mic_state_arr(i,j,k,MicFieldIdx::t3d) <= Real(233.15) && mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                    mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                    mic_state_arr(i,j,k,MicFieldIdx::t3d) = mic_state_arr(i,j,k,MicFieldIdx::t3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) * mic_state_arr(i,j,k,MicFieldIdx::xlf) / mic_state_arr(i,j,k,MicFieldIdx::cpm);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) = Real(0);
                    mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) + mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = Real(0);
                  }
                }

              }

                mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = std::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d));
                mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = std::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d));
                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d));
                mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = std::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d));
                mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = std::max(Real(0), mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d));

                if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::ice_slope) = std::pow(m_mcoef12 * mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d), one/m_mass_d_i);
                  if (mic_state_arr(i,j,k,MicFieldIdx::ice_slope) < m_slope_min_i) {
                    mic_state_arr(i,j,k,MicFieldIdx::ice_slope) = m_slope_min_i;
                    mic_state_arr(i,j,k,MicFieldIdx::n0i) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::ice_slope)) * mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) / m_mcoef12;
                    mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0i) / mic_state_arr(i,j,k,MicFieldIdx::ice_slope);
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::ice_slope) > m_slope_max_i) {
                    mic_state_arr(i,j,k,MicFieldIdx::ice_slope) = m_slope_max_i;
                    mic_state_arr(i,j,k,MicFieldIdx::n0i) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::ice_slope)) * mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) / m_mcoef12;
                    mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0i) / mic_state_arr(i,j,k,MicFieldIdx::ice_slope);
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_r) = std::pow(m_circle_ratio * m_rho_water * mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d), one/three);

                  if (mic_state_arr(i,j,k,MicFieldIdx::slope_r) < m_slope_min_r) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_r) = m_slope_min_r;
                    mic_state_arr(i,j,k,MicFieldIdx::n0r) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / (m_circle_ratio * m_rho_water);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0r) / mic_state_arr(i,j,k,MicFieldIdx::slope_r);
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_r) > m_slope_max_r) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_r) = m_slope_max_r;
                    mic_state_arr(i,j,k,MicFieldIdx::n0r) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::slope_r)) * mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) / (m_circle_ratio * m_rho_water);
                    mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0r) / mic_state_arr(i,j,k,MicFieldIdx::slope_r);
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                  Real dum = mic_state_arr(i,j,k,MicFieldIdx::pres) / (Real(287.15) * mic_state_arr(i,j,k,MicFieldIdx::t3d));
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = Real(0.0005714) * (mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) / Real(1.0e6) * dum) + Real(0.2714);
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = one/(amrex::Math::powi<2>(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape))) - one;
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = std::max(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(2));
                  mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) = std::min(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape), Real(10.0));

                  mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = std::pow(m_mcoef26 * mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) * gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.0)) /
                                  (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) * gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)), one/three);

                  Real slope_min_loc = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one) / Real(60.0e-6);
                  Real slope_max_loc = (mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one) / Real(1.0e-6);

                  if (mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) < slope_min_loc) {
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = slope_min_loc;
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::exp(three * std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope)) + std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d)) +
                                           std::log(gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)) - std::log(gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.0)))) / m_mcoef26;
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) > slope_max_loc) {
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_slope) = slope_max_loc;
                    mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::exp(three * std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_slope)) + std::log(mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d)) +
                                           std::log(gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + one)) - std::log(gamma_eval(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape) + Real(4.0)))) / m_mcoef26;
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_s) = std::pow(m_mcoef1 * mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d), one/m_mass_d_s);

                  if (mic_state_arr(i,j,k,MicFieldIdx::slope_s) < m_slope_min_s) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_s) = m_slope_min_s;
                    mic_state_arr(i,j,k,MicFieldIdx::n0s) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::slope_s)) * mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / m_mcoef1;
                    mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0s) / mic_state_arr(i,j,k,MicFieldIdx::slope_s);
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_s) > m_slope_max_s) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_s) = m_slope_max_s;
                    mic_state_arr(i,j,k,MicFieldIdx::n0s) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::slope_s)) * mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) / m_mcoef1;
                    mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0s) / mic_state_arr(i,j,k,MicFieldIdx::slope_s);
                  }
                }

                if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= m_min_mix_ratio) {
                  mic_state_arr(i,j,k,MicFieldIdx::slope_g) = std::pow(m_mcoef2 * mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) / mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d), one/m_mass_d_g);

                  if (mic_state_arr(i,j,k,MicFieldIdx::slope_g) < m_slope_min_g) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_g) = m_slope_min_g;
                    mic_state_arr(i,j,k,MicFieldIdx::n0g) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::slope_g)) * mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / m_mcoef2;
                    mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0g) / mic_state_arr(i,j,k,MicFieldIdx::slope_g);
                  } else if (mic_state_arr(i,j,k,MicFieldIdx::slope_g) > m_slope_max_g) {
                    mic_state_arr(i,j,k,MicFieldIdx::slope_g) = m_slope_max_g;
                    mic_state_arr(i,j,k,MicFieldIdx::n0g) = amrex::Math::powi<4>(mic_state_arr(i,j,k,MicFieldIdx::slope_g)) * mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) / m_mcoef2;
                    mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d) = mic_state_arr(i,j,k,MicFieldIdx::n0g) / mic_state_arr(i,j,k,MicFieldIdx::slope_g);
                  }
                }
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::effi) = TwoMomentRadius::ice_radius_from_slope(mic_state_arr(i,j,k,MicFieldIdx::ice_slope));
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::effi) = Real(25.0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_s) = three / mic_state_arr(i,j,k,MicFieldIdx::slope_s) / Real(2) * Real(1.0e6);
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_s) = Real(25.0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_r) = three / mic_state_arr(i,j,k,MicFieldIdx::slope_r) / Real(2) * Real(1.0e6);
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_r) = Real(25.0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_c) = TwoMomentRadius::droplet_radius_from_slope(mic_state_arr(i,j,k,MicFieldIdx::cloud_gamma_shape),
                                                                                                   mic_state_arr(i,j,k,MicFieldIdx::cloud_slope));
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_c) = Real(25.0);
              }

              if (mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d) >= m_min_mix_ratio) {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_g) = three / mic_state_arr(i,j,k,MicFieldIdx::slope_g) / Real(2) * Real(1.0e6);
              } else {
                mic_state_arr(i,j,k,MicFieldIdx::eff_radius_g) = Real(25.0);
              }

              mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d) = std::min(mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d), Real(0.3e6) / mic_state_arr(i,j,k,MicFieldIdx::rho));

              if (number_mode == 0 && m_act_scheme == 2) {
                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) = std::min(mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d), (m_aer_num1 + m_aer_num2) / mic_state_arr(i,j,k,MicFieldIdx::rho));
              }

              if (number_mode == 1) {
                mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d) =
                    drop_to_mix_ratio(m_drop_number, rho_fab_view(i,j,k));
              }
            }

            }

          if(use_mic_cpp_answer) {
              for (int k=klo; k<=khi; k++) {
                  cloud_liq_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::cloud_mass_3d);
                  ice_mass_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::ice_mass_3d);
                  snow_mass_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::snow_mass_3d);
                  rain_mass_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::rain_mass_3d);
                  cloud_num_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::cloud_num_3d);
                  ice_num_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::ice_num_3d);
                  snow_num_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::snow_num_3d);
                  rain_num_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::rain_num_3d);
                  graup_mass_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::graup_mass_3d);
                  graup_num_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::graup_num_3d);

                  pot_temp_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::t3d) / exner_scratch_arr(i,j,k);
                  vapor_arr(i,j,k) = mic_state_arr(i,j,k,MicFieldIdx::vapor_mass_3d);


                  rain_step_arr(i,j,0) = mic_state_arr(i,j,klo,MicFieldIdx::rainfall_rt);
                  snow_step_arr(i,j,0) = mic_state_arr(i,j,klo,MicFieldIdx::snow_part);
                  graupel_step_arr(i,j,0) = mic_state_arr(i,j,klo,MicFieldIdx::graupel_part);
                  snow_frac_arr(i,j,0) = mic_state_arr(i,j,klo,MicFieldIdx::snow_rate) / (mic_state_arr(i,j,klo,MicFieldIdx::rainfall_rt) + Real(1.e-12));
              }

              if (klo == domain_vert_lo) {
                  rain_acc_view(i,j,klo)    += mic_state_arr(i,j,klo,MicFieldIdx::rain_only_part);
                  snow_total_arr(i,j,klo)    += mic_state_arr(i,j,klo,MicFieldIdx::snow_only_part);
                  graupel_total_arr(i,j,klo) += mic_state_arr(i,j,klo,MicFieldIdx::graupel_part);
                  precip_total_arr(i,j,klo)  += mic_state_arr(i,j,klo,MicFieldIdx::rainfall_rt);
              }

            }
         });

          }

          if (run_morr_fort) {
          }

          auto const& abs_temp_arr = mic_field_ptrs[MicVar_TwoMoment::tabs]->array(mfi);
          auto const& condensate_arr   = mic_field_ptrs[MicVar_TwoMoment::qn]->array(mfi);
          auto const& total_water_arr   = mic_field_ptrs[MicVar_TwoMoment::qt]->array(mfi);
          auto const& qprec_view   = mic_field_ptrs[MicVar_TwoMoment::qp]->array(mfi);
          ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
          {
              abs_temp_arr(i,j,k) = pot_temp_arr(i,j,k) * std::pow(pres_arr(i,j,k) / p0, rd_over_cp);
              condensate_arr(i,j,k)   = amrex::max(Real(0), cloud_liq_arr(i,j,k)) + amrex::max(Real(0), ice_mass_arr(i,j,k));
              total_water_arr(i,j,k)   = amrex::max(Real(0), vapor_arr(i,j,k)) + condensate_arr(i,j,k);
              qprec_view(i,j,k)   = amrex::max(Real(0), rain_mass_arr(i,j,k)) + amrex::max(Real(0), snow_mass_arr(i,j,k))
                              + amrex::max(Real(0), graup_mass_arr(i,j,k));
          });

        }
    }
