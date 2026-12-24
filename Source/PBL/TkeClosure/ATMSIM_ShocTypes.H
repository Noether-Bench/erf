#ifndef ATMSIM_SHOC_TYPES_H_
#define ATMSIM_SHOC_TYPES_H_

#include "AtmSim_StateData.H"

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <cctype>
#include <string>

struct ShocRunSettings
{
    amrex::Real lambda_lower    = amrex::Real(0.001);
    amrex::Real lambda_upper   = amrex::Real(0.04);
    amrex::Real lambda_gain  = amrex::Real(2.65);
    amrex::Real lambda_onset = amrex::Real(0.02);

    amrex::Real thl_var_tune   = amrex::Real(1);
    amrex::Real qw_var_tune    = amrex::Real(1);
    amrex::Real qw_thl_cov_tune = amrex::Real(1);
    amrex::Real w_var_tune     = amrex::Real(1);

    amrex::Real mix_length_factor           = amrex::Real(0.5);
    amrex::Real third_moment_coef       = amrex::Real(7.0);
    amrex::Real heat_diff_scale             = amrex::Real(0.1);
    amrex::Real mom_diff_scale             = amrex::Real(0.1);
    amrex::Real taper_zone_depth      = amrex::Real(0.0);
    amrex::Real taper_zone_min_weight = amrex::Real(0.0);

    bool shoc_order15_tke = false;
    bool extra_diag_outputs = false;
    bool column_budget_check = false;
    bool debug_run_report = false;
    bool allow_micro_tend_overlap = false;
    bool signed_tke_source = false;
    SubgridTransportMode subgrid_transport_mode = SubgridTransportMode::DirectUpdate;
    SubgridMomentumMode subgrid_momentum_mode = SubgridMomentumMode::DirectUpdate;
    bool debug_faulty_column = false;
    bool debug_faulty_column_abort = true;
    int debug_faulty_column_max_reports = 8;
    amrex::Real debug_faulty_column_theta_tend_limit    = amrex::Real(10.0);
    amrex::Real debug_faulty_column_q_tend_limit        = amrex::Real(1.0e-2);
    amrex::Real debug_faulty_column_buoy_freq_limit         = amrex::Real(1.0);
    amrex::Real debug_faulty_column_min_dz                  = amrex::Real(1.0);
    amrex::Real debug_faulty_column_scalar_moment_limit = amrex::Real(1.0e4);
    bool debug_skip_pdf_cloud_increment = false;
    bool debug_skip_theta_state_update = false;
    bool debug_skip_moisture_state_update = false;
    bool debug_skip_tke_state_update = false;
};

struct ShocColumnGrid
{
    int nx = 0;
    int ny = 0;
    int ncell = 0;
    int nlev = 0;
    int imin = 0;
    int jmin = 0;
    int kmin = 0;
    int kmax = -1;
};

struct ShocColumnFields
{
    ShocColumnGrid layout;

    amrex::FArrayBox zt;
    amrex::FArrayBox zi;
    amrex::FArrayBox dz;
    amrex::FArrayBox mid_pressure;
    amrex::FArrayBox p_int;
    amrex::FArrayBox rho;
    amrex::FArrayBox pottemp;
    amrex::FArrayBox pressure_ratio_pow;
    amrex::FArrayBox theta_virtual;
    amrex::FArrayBox liq_pot_temp;
    amrex::FArrayBox qv;
    amrex::FArrayBox qc;
    amrex::FArrayBox qi;
    amrex::FArrayBox qw;
    amrex::FArrayBox tabs;
    amrex::FArrayBox tke;
    amrex::FArrayBox u;
    amrex::FArrayBox v;
    amrex::FArrayBox w;
    amrex::FArrayBox dry_static_energy;

    amrex::FArrayBox map_factor_area;

    amrex::FArrayBox bl_height;
    amrex::FArrayBox mo_length;
    amrex::FArrayBox ustar;
    amrex::FArrayBox shoc_mixing_len;
    amrex::FArrayBox stability_freq;
    amrex::FArrayBox isotropy_ratio;
    amrex::FArrayBox tk;
    amrex::FArrayBox tkh;
    amrex::FArrayBox shear_production;
    amrex::FArrayBox buoyancy_production;
    amrex::FArrayBox tkin_dissipation;
    amrex::FArrayBox w_virt_pot_temp_moment;
    amrex::FArrayBox shoc_cloud_frac;
    amrex::FArrayBox shoc_condensate;
    amrex::FArrayBox shoc_condensate_var;
    amrex::FArrayBox w_condensate_moment;
    amrex::FArrayBox shoc_condensation;
    amrex::FArrayBox condensate_evap;

    amrex::FArrayBox liq_pot_temp_moment;
    amrex::FArrayBox qtot_moment;
    amrex::FArrayBox qtot_liq_pot_temp_moment;
    amrex::FArrayBox w_liq_pot_temp_moment;
    amrex::FArrayBox w_qtot_moment;
    amrex::FArrayBox uw_cov;
    amrex::FArrayBox vw_cov;
    amrex::FArrayBox tke_transport_cov;
    amrex::FArrayBox w3;
    amrex::FArrayBox w_moment;

    amrex::FArrayBox theta_liq_base;
    amrex::FArrayBox pot_temp_base;
    amrex::FArrayBox vapor_base;
    amrex::FArrayBox liq_base;
    amrex::FArrayBox ice_base;
    amrex::FArrayBox wind_u_base;
    amrex::FArrayBox wind_v_base;
    amrex::FArrayBox tke_reference_fab;

    amrex::FArrayBox pot_temp_tendency;
    amrex::FArrayBox vapor_tendency;
    amrex::FArrayBox cloud_water_tendency;
    amrex::FArrayBox cloud_ice_tendency;
    amrex::FArrayBox wind_u_tend;
    amrex::FArrayBox wind_v_tend;
    amrex::FArrayBox tkin_tendency;
    amrex::FArrayBox surf_sensible_flux;
    amrex::FArrayBox surf_latent_flux;
    amrex::FArrayBox surf_stress_u;
    amrex::FArrayBox surf_stress_v;
};

inline void
load_shoc_runtime_settings (ShocRunSettings& opts)
{
    amrex::ParmParse pp("sim.sgs_pbl");

    pp.query("lambda_lower", opts.lambda_lower);
    pp.query("lambda_upper", opts.lambda_upper);
    pp.query("lambda_gain", opts.lambda_gain);
    pp.query("lambda_onset", opts.lambda_onset);
    pp.query("thl_var_tune", opts.thl_var_tune);
    pp.query("qw_var_tune", opts.qw_var_tune);
    pp.query("qw_thl_cov_tune", opts.qw_thl_cov_tune);
    pp.query("w_var_tune", opts.w_var_tune);
    pp.query("mix_length_factor", opts.mix_length_factor);
    pp.query("third_moment_coef", opts.third_moment_coef);
    pp.query("heat_diff_scale", opts.heat_diff_scale);
    pp.query("mom_diff_scale", opts.mom_diff_scale);
    pp.query("taper_zone_depth", opts.taper_zone_depth);
    pp.query("taper_zone_min_weight", opts.taper_zone_min_weight);
    pp.query("shoc_order15_tke", opts.shoc_order15_tke);
    pp.query("extra_diag_outputs", opts.extra_diag_outputs);
    for (const char* key : {"apply_tms", "check_flux_state"}) {
        if (pp.contains(key)) {
            amrex::Abort(std::string("sim.sgs_pbl.") + key + " is no longer accepted: it was an option "
                         "of the EAMxx LEGACY_CLOSURE_PBL, which has been removed, and native LEGACY_CLOSURE_PBL does not use it");
        }
    }
    pp.query("column_budget_check", opts.column_budget_check);
    pp.query("debug_run_report", opts.debug_run_report);
    pp.query("allow_micro_tend_overlap", opts.allow_micro_tend_overlap);
    pp.query("signed_tke_source", opts.signed_tke_source);
    pp.query("debug_faulty_column", opts.debug_faulty_column);
    pp.query("debug_faulty_column_abort", opts.debug_faulty_column_abort);
    pp.query("debug_faulty_column_max_reports", opts.debug_faulty_column_max_reports);
    pp.query("debug_faulty_column_theta_tend_limit", opts.debug_faulty_column_theta_tend_limit);
    pp.query("debug_faulty_column_q_tend_limit", opts.debug_faulty_column_q_tend_limit);
    pp.query("debug_faulty_column_buoy_freq_limit", opts.debug_faulty_column_buoy_freq_limit);
    pp.query("debug_faulty_column_min_dz", opts.debug_faulty_column_min_dz);
    pp.query("debug_faulty_column_scalar_moment_limit", opts.debug_faulty_column_scalar_moment_limit);
    pp.query("debug_skip_pdf_cloud_increment", opts.debug_skip_pdf_cloud_increment);
    pp.query("debug_skip_theta_state_update", opts.debug_skip_theta_state_update);
    pp.query("debug_skip_moisture_state_update", opts.debug_skip_moisture_state_update);
    pp.query("debug_skip_tke_state_update", opts.debug_skip_tke_state_update);

    read_tke_transport_modes(opts.subgrid_transport_mode, opts.subgrid_momentum_mode);
}

inline void
check_shoc_runtime_settings (const ShocRunSettings& opts)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.lambda_lower > 0.0, "sim.sgs_pbl.lambda_lower must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.lambda_upper >= opts.lambda_lower,
                                     "sim.sgs_pbl.lambda_upper must be >= lambda_lower");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.mix_length_factor > 0.0, "sim.sgs_pbl.mix_length_factor must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.heat_diff_scale >= 0.0, "sim.sgs_pbl.heat_diff_scale must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.mom_diff_scale >= 0.0, "sim.sgs_pbl.mom_diff_scale must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.taper_zone_depth >= 0.0,
                                     "sim.sgs_pbl.taper_zone_depth must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.taper_zone_min_weight >= 0.0 &&
                                     opts.taper_zone_min_weight <= 1.0,
                                     "sim.sgs_pbl.taper_zone_min_weight must be in [0, 1]");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.debug_faulty_column_max_reports > 0,
                                     "sim.sgs_pbl.debug_faulty_column_max_reports must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.debug_faulty_column_theta_tend_limit > 0.0,
                                     "sim.sgs_pbl.debug_faulty_column_theta_tend_limit must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.debug_faulty_column_q_tend_limit > 0.0,
                                     "sim.sgs_pbl.debug_faulty_column_q_tend_limit must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.debug_faulty_column_buoy_freq_limit > 0.0,
                                     "sim.sgs_pbl.debug_faulty_column_buoy_freq_limit must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.debug_faulty_column_min_dz > 0.0,
                                     "sim.sgs_pbl.debug_faulty_column_min_dz must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(opts.debug_faulty_column_scalar_moment_limit > 0.0,
                                     "sim.sgs_pbl.debug_faulty_column_scalar_moment_limit must be positive");
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
closure_valid_comp (int comp, int ncomp)
{
    return comp >= 0 && comp < ncomp;
}

template <typename T>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
T
clamp_range (T value, T lo, T hi)
{
    return amrex::max(lo, amrex::min(value, hi));
}

#endif
