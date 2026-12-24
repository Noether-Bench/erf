#ifndef ATMSIM_TWOMOMENT_H
#define ATMSIM_TWOMOMENT_H

#include <memory>
#include <string>
#include <vector>

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFabUtil.H>

#include "AtmSim_Constants.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_ColumnGatherer.H"
#include "AtmSim_MicrophysicsUtils.H"
#include "ATMSIM_NoMoistModel.H"
#include "ATMSIM_SurfaceRainfall.H"

namespace MicVar_TWOMOMENT {
   enum {
      rho = 0,
      pottemp,
      tabs,
      pres,
      qv,
      qc,
      qi,
      qr,
      qs,
      qg,
      nn,
      nc,
      nr,
      rain_precip_sum,
      snow_precip_sum,
      graupel_precip_sum,
      total_precip_sum,
      VarCount
   };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void twomoment_copy_state_to_micro_cell (
    const amrex::Array4<const amrex::Real>& states,
    const amrex::Array4<const amrex::Real>& base,
    const amrex::Array4<amrex::Real>& rho,
    const amrex::Array4<amrex::Real>& pottemp,
    const amrex::Array4<amrex::Real>& tabs,
    const amrex::Array4<amrex::Real>& pres,
    const amrex::Array4<amrex::Real>& qv,
    const amrex::Array4<amrex::Real>& qc,
    const amrex::Array4<amrex::Real>& qi,
    const amrex::Array4<amrex::Real>& qr,
    const amrex::Array4<amrex::Real>& qs,
    const amrex::Array4<amrex::Real>& qg,
    const amrex::Real rdOverCp,
    const bool anelastic_p0_flag,
    const int i, const int j, const int k) noexcept
{
    const amrex::Real cell_density = states(i,j,k,ConsDensity_comp);
    const amrex::Real dens_potential = states(i,j,k,RhoPotTemp_comp);
    rho(i,j,k) = cell_density;
    pottemp(i,j,k) = dens_potential / cell_density;
    qv(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist1_comp) / cell_density);
    qc(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist2_comp) / cell_density);
    qi(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist3_comp) / cell_density);
    qr(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist4_comp) / cell_density);
    qs(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist5_comp) / cell_density);
    qg(i,j,k) = amrex::max(amrex::Real(0.0), states(i,j,k,RhoMoist6_comp) / cell_density);

    const amrex::Real p0 = anelastic_p0_flag
        ? base(i,j,k,ReferenceProfile::pbase_comp) : amrex::Real(0.0);
    const PressureTempState air_state = state_from_rho_theta(
        cell_density, dens_potential, qv(i,j,k), rdOverCp,
        anelastic_p0_flag, p0);
    tabs(i,j,k) = air_state.temperature;
    pres(i,j,k) = air_state.pressure_pascal;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real twomoment_theta_from_temperature_and_pressure (
    const amrex::Real temperature,
    const amrex::Real pressure,
    const amrex::Real configured_rd_over_cp,
    const bool anelastic_p0_flag) noexcept
{
    const amrex::Real theta_kappa = anelastic_p0_flag
        ? configured_rd_over_cp : dry_r_over_spheat;
    return getThetaFromTempPressure(temperature, pressure, theta_kappa);
}

constexpr amrex::Real twomoment_literal (double d)
{
    return amrex::Real(static_cast<float>(d));
}

namespace DBLMOM6Sed {
    enum { qi = 0  , qr  , qs  , qg  , nr  , NumComps };
}

class DBLMOM6 : public NoMoistModel {
    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;

public:
    DBLMOM6 () {}
    virtual ~DBLMOM6 () = default;

    void Define (SolverSettings& sc) override
    {
        m_moisture_scheme = sc.moist_physics_kind;
        m_rdOverCp = sc.rdOverCp;
        set_anelastic_p0_mode(sc);
        m_avg_plane = sc.average_plane_axis;
        m_allow_cond = (!sc.pbl_blocks_condensation(m_level));
    }

    static constexpr amrex::Real dt_cloud_max    = twomoment_literal(120.0);
    static constexpr amrex::Real n0r        = twomoment_literal(8.0e6);
    static constexpr amrex::Real vcoefr       = twomoment_literal(841.9);
    static constexpr amrex::Real vexpr       = twomoment_literal(0.8);
    static constexpr amrex::Real r0         = twomoment_literal(0.8e-5);
    static constexpr amrex::Real autoconv_eff      = twomoment_literal(0.55);
    static constexpr amrex::Real num_conc_ref       = twomoment_literal(3.0e8);
    static constexpr amrex::Real num_conc_lo      = twomoment_literal(5.0e7);
    static constexpr amrex::Real num_conc_hi      = twomoment_literal(5.0e8);
    static constexpr amrex::Real air_visc       = twomoment_literal(1.718e-5);
    static constexpr amrex::Real vcoefs       = twomoment_literal(11.72);
    static constexpr amrex::Real vexps       = twomoment_literal(0.41);
    static constexpr amrex::Real slope_rmax  = twomoment_literal(5.0e4);
    static constexpr amrex::Real slope_rmin  = twomoment_literal(2.0e3);
    static constexpr amrex::Real slope_smax  = twomoment_literal(1.0e5);
    static constexpr amrex::Real slope_cmax  = twomoment_literal(5.0e5);
    static constexpr amrex::Real slope_cmin  = twomoment_literal(2.0e4);
    static constexpr amrex::Real ice_diam_scale      = twomoment_literal(11.9);
    static constexpr amrex::Real ice_diam_max      = twomoment_literal(500.0e-6);
    static constexpr amrex::Real frz_coef1      = twomoment_literal(100.0);
    static constexpr amrex::Real frz_coef2      = twomoment_literal(0.66);
    static constexpr amrex::Real min_hydro_mixing     = twomoment_literal(1.0e-9);
    static constexpr amrex::Real cloud_num_min      = twomoment_literal(1.0e1);
    static constexpr amrex::Real rain_num_min      = twomoment_literal(1.0e-2);
    static constexpr amrex::Real colleff_c      = twomoment_literal(1.0);
    static constexpr amrex::Real snow_bulk_density  = twomoment_literal(100.0);
    static constexpr amrex::Real qs0        = twomoment_literal(6.0e-4);
    static constexpr amrex::Real snow_intercept_max     = twomoment_literal(1.0e11);
    static constexpr amrex::Real n0s        = twomoment_literal(2.0e6);
    static constexpr amrex::Real snow_alpha = twomoment_literal(0.12);
    static constexpr amrex::Real sat_ratio_max     = twomoment_literal(1.0048);
    static constexpr amrex::Real act_expo       = twomoment_literal(0.6);
    static constexpr amrex::Real act_radius       = twomoment_literal(1.5);
    static constexpr amrex::Real coll_kernel1      = twomoment_literal(3.03e3);
    static constexpr amrex::Real coll_kernel2      = twomoment_literal(2.59e15);
    static constexpr amrex::Real diam100um      = twomoment_literal(1.0e-4);
    static constexpr amrex::Real diam600um      = twomoment_literal(6.0e-4);
    static constexpr amrex::Real diam2000um     = twomoment_literal(2000.0e-6);
    static constexpr amrex::Real diam82um       = twomoment_literal(82.0e-6);
    static constexpr amrex::Real diam15um       = twomoment_literal(15.0e-6);

    void Init (const amrex::MultiFab& state_working,
               const amrex::BoxArray& grids,
               const amrex::Geometry& geom,
               const amrex::Real& advance_timestep,
               std::unique_ptr<amrex::MultiFab>& z_phys_nd,
               std::unique_ptr<amrex::MultiFab>& jacobian_cc) override;

    void Set_min_spacing (const amrex::Real min_vert_spacing) override { m_min_layer_thickness = min_vert_spacing; }

    void Set_Cell_Mask (amrex::iMultiFab* land_flag) override { m_land_mask = land_flag; }

    void Import_State_to_Micro (const amrex::MultiFab& state_working) override;
    void Import_State_to_Micro (const amrex::MultiFab& state_working,
                              const amrex::MultiFab* background_state);
    void Transfer_Micro_to_State (amrex::MultiFab& state_working) override;

    void Refresh_Micro_Vars (amrex::MultiFab& state_working,
                            const amrex::MultiFab* background_state) override;

    void Refresh_Micro_Vars (amrex::MultiFab& state_working) override
    {
        Import_State_to_Micro(state_working);
    }

    void Refresh_Cons_Fields (amrex::MultiFab& state_working,
                            const amrex::MultiFab&  ) override
    {
        Transfer_Micro_to_State(state_working);
    }

    void Advance (const amrex::Real& advance_timestep,
                  const SolverSettings& solveConfig) override;

    const SettlingFlux* Settling_Flux () const override { return &m_settling_flux; }

    amrex::MultiFab* MoistVar_Ptr (const int& fieldIndex) override
    {
        AMREX_ALWAYS_ASSERT(fieldIndex < m_moist_field_count);
        return mic_field_ptrs[MicFieldMap[fieldIndex]].get();
    }

    int MoistVar_Size () override { return m_moist_field_count; }
    int StateVar_Moist_Size () override { return n_wet_slots; }
    int StateVar_Moist_NumConc_Size () override { return n_moist_numconc_comps; }

    void MoistVar_Restart_Vars (const SolverSettings&,
                              std::vector<int>& a_field_indices,
                              std::vector<std::string>& a_names) const override
    {
        a_field_indices = {0, 1, 2, 3};
        a_names = {"RainAccum", "SnowAccum", "GraupAccum", "PrecipAccum"};
    }

    SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int&) const override
    {
        SfcPrecipAccumFields sources;
        sources.total   = {mic_field_ptrs[MicVar_TWOMOMENT::total_precip_sum].get(), bulk_dens_water / amrex::Real(1000.0)};
        sources.rainfall_src    = {mic_field_ptrs[MicVar_TWOMOMENT::rain_precip_sum].get(), bulk_dens_water / amrex::Real(1000.0)};
        sources.snowfall_src    = {mic_field_ptrs[MicVar_TWOMOMENT::snow_precip_sum].get(), bulk_dens_water / amrex::Real(1000.0)};
        sources.soft_ice = {mic_field_ptrs[MicVar_TWOMOMENT::graupel_precip_sum].get(), bulk_dens_water / amrex::Real(1000.0)};
        sources.rest_ice_flag = true;
        return sources;
    }

    void StepColumns (const amrex::Real& advance_timestep,
                         const SolverSettings& sc);

private:
    int m_moist_field_count = 4;
    int n_wet_slots = 9;
    int n_moist_numconc_comps = 3;

    amrex::Vector<int> MicFieldMap;

    amrex::Geometry m_geom;
    amrex::Real dt{0.0};
    amrex::Real m_min_layer_thickness{0.0};
    amrex::Real m_ccn_base{100.0e6};
    int nlev{0}, zlo{0}, zhi{0};
    int m_avg_plane{2};
    bool m_allow_cond{true};
    amrex::Real m_rdOverCp{dry_r_over_spheat};
    MoistureScheme m_moisture_scheme{MoistureScheme::None};

    amrex::MultiFab* m_height_nodes{nullptr};
    amrex::MultiFab* m_jac_det_cc{nullptr};
    amrex::iMultiFab* m_land_mask{nullptr};

    amrex::Array<SharedFabHandle, MicVar_TWOMOMENT::VarCount> mic_field_ptrs;

    ColumnGatherer m_column_layout;

    SettlingFlux m_settling_flux;


    bool m_hail_mode{false};
    amrex::Real m_intercept_g{0}, m_graup_dens{0}, m_vcoefg{0}, m_vexpg{0}, m_slope_gmax{0};

    void precompute_scheme_coeffs ();

    amrex::Real m_circle_ratio_wdm6{0}, m_latent_slope{0};
    amrex::Real m_qc_ref{0}, m_qc_threshold1{0}, m_autoconv_coef{0}, m_cloud_drop_coef{0};
    amrex::Real m_vexpr1{0}, m_vexpr2{0}, m_vexpr3{0}, m_vexpr4{0}, m_vexpr5{0}, m_vexpr6{0}, m_vexpr7{0};
    amrex::Real m_vexpr2o5{0}, m_vexpr3o5{0};
    amrex::Real m_gamma1r{0}, m_gamma2r{0}, m_gamma3r{0}, m_rain_gamma4{0}, m_gamma5r{0}, m_gamma6r{0}, m_rain_gamma7{0};
    amrex::Real m_gamma5ro2{0}, m_gamma7ro2{0};
    amrex::Real m_fallvel_r{0}, m_rain_vel_num_coef{0}, m_colleff_r{0}, m_accr_coef_r{0};
    amrex::Real m_pcoefr1{0}, m_pcoefr2{0}, m_mass_max{0}, m_ice_mass_max{0};
    amrex::Real m_pi_dens_n0r{0}, m_rain_drop_coef{0};
    amrex::Real m_vexps1{0}, m_vexps2{0}, m_vexps3{0}, m_vexps4{0};
    amrex::Real m_gamma1s{0}, m_gamma3s{0}, m_gamma4s{0}, m_gamma5so2{0};
    amrex::Real m_fallvel_s{0}, m_accr_coef_s{0}, m_pcoefs1{0}, m_pcoefs2{0};
    amrex::Real m_pi_dens_n0s{0}, m_accretion_coef_c{0};
    amrex::Real m_vexpg1{0}, m_vexpg2{0}, m_vexpg3{0}, m_vexpg4{0};
    amrex::Real m_gamma1g{0}, m_gamma3g{0}, m_gamma4g{0}, m_gamma5go2{0};
    amrex::Real m_fallvel_g{0}, m_accretion_coef_g{0}, m_pcoefg1{0}, m_pcoefg2{0}, m_graupel_intercept_coef{0};
    amrex::Real m_invslopecmax{0}, m_invslopec2max{0}, m_invslopec3max{0};
    amrex::Real m_invslopermax{0}, m_invslopesmax{0}, m_invslopegmax{0};
    amrex::Real m_invsloperbmax{0}, m_invslopesbmax{0}, m_invslopegbmax{0};
    amrex::Real m_invsloper2max{0}, m_invslopes2max{0}, m_invslopeg2max{0};
    amrex::Real m_invsloper3max{0}, m_invslopes3max{0}, m_invslopeg3max{0};
};

#endif
