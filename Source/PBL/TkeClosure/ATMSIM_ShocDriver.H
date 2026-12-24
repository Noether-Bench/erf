#ifndef ATMSIM_CLOSURE_DRIVER_H_
#define ATMSIM_CLOSURE_DRIVER_H_

#include "AtmSim_ClosureDiagnostics.H"
#include "ATMSIM_ShocTypes.H"
#include "ATMSIM_ShocColumnFiller.H"
#include "AtmSim_ClosureColumnData.H"

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <memory>

bool closure_boxarray_spans_full_height (const amrex::BoxArray& ba,
                                      const amrex::Box& domain);

inline bool
closure_layout_requires_number_closure (const MoistureSlots& indices,
                                     int ncomp) noexcept
{
    return closure_valid_comp(indices.nc, ncomp) || closure_valid_comp(indices.ni, ncomp);
}

inline bool
closure_driver_state_update_layout_supported (const MoistureSlots& indices,
                                           int ncomp,
                                           std::string& error_message)
{
    if (!closure_layout_requires_number_closure(indices, ncomp)) {
        return true;
    }

    error_message =
        "Native LEGACY_CLOSURE_PBL state_update does not yet support number-aware microphysics layouts with condensevapor/ice number concentrations. A number closure is required before LEGACY_CLOSURE_PBL can update condensevapor mass in these layouts.";
    return false;
}

class ClosureDriver
{
public:
    explicit ClosureDriver (int lev, const SolverSettings& solver_config);

    void advance (amrex::MultiFab& cons,
                  amrex::MultiFab& xvel,
                  amrex::MultiFab& yvel,
                  amrex::MultiFab& zvel,
                  amrex::MultiFab* stress13_mf,
                  amrex::MultiFab* stress23_mf,
                  amrex::MultiFab* heat_flux_zface,
                  amrex::MultiFab* vap_flux3,
                  amrex::MultiFab* turb_diffusivity,
                  amrex::MultiFab& z_phys_nd,
                  const amrex::Geometry& geom,
                  double dt,
                  const amrex::MultiFab* map_factor_x = nullptr,
                  const amrex::MultiFab* map_factor_y = nullptr);

    void compute_diffusivities () const;
    void apply_diffusive_stresses () const;
    void accumulate_fast_forcing (amrex::Vector<amrex::MultiFab>& S_rhs) const;
    void accumulate_slow_forcing (const amrex::MFIter& mfi,
                        const amrex::Box& tbx,
                        const amrex::Array4<amrex::Real>& cell_tendency) const;
    bool updates_momentum_state () const;
    bool suppresses_momentum_mixing () const;
    bool owns_scalar_sfc_fluxes () const;
    bool summary_logging_on () const { return m_run_options.debug_run_report; }
    bool provides_diag_fields () const { return m_mixing_coeffs_cc.isDefined(); }
    bool has_used_surface_fluxes () const
    {
        return m_mcoef_sensible_flux_cc.isDefined() && m_mcoef_latent_flux_cc.isDefined();
    }
    const amrex::MultiFab& native_diag_mf () const { return m_mixing_coeffs_cc; }
    const amrex::MultiFab& bl_height_diag () const { return m_pbl_height_cc; }
    const amrex::MultiFab& used_sens_flux_diagnostics () const
    {
        return m_mcoef_sensible_flux_cc;
    }
    const amrex::MultiFab& used_latent_flux_diagnostics () const
    {
        return m_mcoef_latent_flux_cc;
    }
    const amrex::MultiFab& pbl_ustar_diagnostics () const { return m_friction_vel_cc; }
    const amrex::MultiFab& pbl_mo_len_diagnostics () const { return m_mo_len_cc; }
    const amrex::MultiFab& shoc_cloud_frac_diagnostics () const { return m_cloud_cover_cc; }
    const amrex::MultiFab& shoc_cloud_liquid_diagnostics () const { return m_cloud_liquid_cc; }
    const amrex::MultiFab& shoc_cloud_liquid2_diagnostics () const { return m_ql_moment_cc; }
    const amrex::MultiFab& shoc_condensate_diagnostics () const { return m_condensate_cc; }
    const amrex::MultiFab& w_second_moment_diag () const { return m_w_moment_cc; }
    const amrex::MultiFab& wqls_second_moment_diag () const { return m_wqls_moment_cc; }
    const amrex::MultiFab& wthv_second_moment_diag () const { return m_wthv_moment_cc; }
    const amrex::MultiFab& thl_second_moment_diag () const { return m_thl_moment_cc; }
    const amrex::MultiFab& qw_second_moment_diag () const { return m_qw_moment_cc; }
    const amrex::MultiFab& qwthl_second_moment_diag () const { return m_qwthl_moment_cc; }
    const amrex::MultiFab& wthl_second_moment_diag () const { return m_wthl_moment_cc; }
    const amrex::MultiFab& wqw_second_moment_diag () const { return m_wqw_moment_cc; }
    const amrex::MultiFab& w_third_moment_diag () const { return m_w_third_cc; }
    const amrex::MultiFab& stability_freq_diagnostics () const { return m_buoyancy_freq_cc; }
    const amrex::MultiFab& turb_isotropy_field () const { return m_turb_isotropy_cc; }
    const amrex::MultiFab& shear_production_diagnostics () const { return m_tke_shear_source_cc; }
    const amrex::MultiFab& buoyancy_production_diagnostics () const { return m_tke_buoyancy_source_cc; }
    const amrex::MultiFab& eddy_dissipation_diagnostics () const { return m_tke_dissipation_cc; }
    bool has_cloud_cover () const { return m_cloud_cover_cc.isDefined(); }

    enum RetainedComp { Retained_tk = 0, Retained_tkh, Retained_known, Retained_wthv_moment,
                       Retained_cloud_cover, RetainedSlotCount };
    bool has_retained_values () const { return m_retained_turb_valid; }
    void read_retained_values (amrex::MultiFab& dst) const;
    void write_retained_values (const amrex::MultiFab& src);
    static void write_retained_unknown (amrex::MultiFab& mf);

private:
    int m_lev;
    ShocRunSettings m_run_options;
    MoistureSlots m_moisture_comp_ids;

    amrex::MultiFab m_theta_forcing_cc;
    amrex::MultiFab m_qv_forcing_cc;
    amrex::MultiFab m_qc_forcing_cc;
    amrex::MultiFab m_qi_forcing_cc;
    amrex::MultiFab m_tke_forcing_cc;
    amrex::MultiFab m_u_forcing_cc;
    amrex::MultiFab m_v_forcing_cc;
    amrex::MultiFab m_u_forcing_fc;
    amrex::MultiFab m_v_forcing_fc;
    amrex::MultiFab m_mixing_coeffs_cc;
    amrex::MultiFab m_retained_turb_cc;
    amrex::MultiFab m_retained_wthv_moment_cc;
    amrex::MultiFab m_mcoef_sensible_flux_cc;
    amrex::MultiFab m_mcoef_latent_flux_cc;
    amrex::MultiFab m_pbl_height_cc;
    amrex::MultiFab m_friction_vel_cc;
    amrex::MultiFab m_mo_len_cc;
    amrex::MultiFab m_cloud_cover_cc;
    amrex::MultiFab m_cloud_liquid_cc;
    amrex::MultiFab m_ql_moment_cc;
    amrex::MultiFab m_condensate_cc;
    amrex::MultiFab m_w_moment_cc;
    amrex::MultiFab m_wqls_moment_cc;
    amrex::MultiFab m_wthv_moment_cc;
    amrex::MultiFab m_thl_moment_cc;
    amrex::MultiFab m_qw_moment_cc;
    amrex::MultiFab m_qwthl_moment_cc;
    amrex::MultiFab m_wthl_moment_cc;
    amrex::MultiFab m_wqw_moment_cc;
    amrex::MultiFab m_w_third_cc;
    amrex::MultiFab m_buoyancy_freq_cc;
    amrex::MultiFab m_turb_isotropy_cc;
    amrex::MultiFab m_tke_shear_source_cc;
    amrex::MultiFab m_tke_buoyancy_source_cc;
    amrex::MultiFab m_tke_dissipation_cc;
    amrex::MultiFab* m_mcoef_state_ptr = nullptr;
    amrex::MultiFab* m_heat_flux_ptr = nullptr;
    amrex::MultiFab* m_moisture_flux_ptr = nullptr;
    amrex::MultiFab* m_stress_xz_ptr = nullptr;
    amrex::MultiFab* m_stress_yz_ptr = nullptr;
    amrex::MultiFab* m_diffusivities_ptr = nullptr;
    amrex::Vector<std::unique_ptr<ClosureColumnWorkspace>> m_column_scratch_pool;
    int m_advance_count = 0;
    bool m_retained_turb_valid = false;

    void allocate_if_needed (const amrex::MultiFab& cons,
                         const amrex::MultiFab& xvel,
                         const amrex::MultiFab& yvel,
                         const amrex::MultiFab& turb_diffusivity);
    void seed_retained_turbulence (ShocColumnFields& col,
                                  const amrex::MFIter& mfi,
                                  const amrex::MultiFab& cons,
                                  const amrex::MultiFab& turb_diffusivity) const;
    void store_retained_turbulence (const ShocColumnFields& col,
                                   const amrex::MFIter& mfi);
    void seed_retained_buoyancy_flux (ShocColumnFields& col,
                                     const amrex::MFIter& mfi) const;
    void store_retained_buoyancy_flux (const ShocColumnFields& col,
                                      const amrex::MFIter& mfi);
    void commit_state_update (amrex::MultiFab& cons,
                             amrex::MultiFab& xvel,
                             amrex::MultiFab& yvel,
                             double dt) const;
    void validate_column_fields (const ShocColumnFields& col,
                                 const amrex::MFIter& mfi,
                                 const amrex::MultiFab& z_phys_nd,
                                 const amrex::MultiFab* heat_flux_zface,
                                 const amrex::MultiFab* vap_flux3,
                                 const amrex::MultiFab* stress13_mf,
                                 const amrex::MultiFab* stress23_mf,
                                 const amrex::Geometry& geom,
                                 double dt) const;
    void emit_debug_summary (double dt) const;
};
#endif
