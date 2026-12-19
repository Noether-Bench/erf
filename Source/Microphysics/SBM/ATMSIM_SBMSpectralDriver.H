#ifndef ATMSIM_SBM_SPECTRAL_DRIVER_H_
#define ATMSIM_SBM_SPECTRAL_DRIVER_H_

#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMConstraintBundles.H"
#include "ATMSIM_SBMAdvectionBoundary.H"
#include "ATMSIM_SBMParticleExchange.H"
#include "ATMSIM_SBMDomainFaces.H"
#include "AncillaryState/ATMSIM_AuxiliaryStage.H"

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_IntVect.H>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace atmsim_sbm {

class SBMAMRSeamLedger;
class SBMStateValidator;

struct SBMAMRGhostSampler {
    amrex::IntVect fine_cell{0};
    int global_comp_id{0};
    int target_stage{-1};
    int target_role{0};
    amrex::Real* captured_intensive_device{nullptr};
    amrex::Real* captured_endpoint_device{nullptr};
    int* capture_flag_device{nullptr};
    int* endpoint_flag_device{nullptr};
    amrex::IntVect captured_face{-1};
    int captured_face_direction{-1};
    int captured_stage{-1};
    int captured_mass_component{-1};
    int captured_number_component{-1};
    int captured_property_component{-1};
    amrex::Real* captured_physical_stencil_device{nullptr};
    amrex::Real* captured_endpoint_stencil_device{nullptr};
    amrex::Real* captured_mass_rate_device{nullptr};
    amrex::Real* captured_number_rate_device{nullptr};
    amrex::Real* captured_property_rate_device{nullptr};
    amrex::Real* captured_high_mass_rate_device{nullptr};
    amrex::Real* captured_high_number_rate_device{nullptr};
    amrex::Real* captured_high_property_rate_device{nullptr};
    amrex::Real* captured_low_mass_rate_device{nullptr};
    amrex::Real* captured_low_number_rate_device{nullptr};
    amrex::Real* captured_low_property_rate_device{nullptr};
    amrex::Real* captured_lambda_device{nullptr};
    int* captured_rate_flag_device{nullptr};
    int bypassed_global_component{-1};
    bool seed_finite_sentinel{false};
    bool skip_write_count_only{false};
    amrex::Real sentinel_value{amrex::Real(0.25)};
};

struct SBMAMRCoarseSnapshot {
    const amrex::MultiFab* coarse_cons_old{nullptr};
    const amrex::MultiFab* parent_state_new{nullptr};
    double old_time{0.0};
    double new_time{0.0};
    double fine_step_interval{0.0};
    amrex::IntVect refinement_ratio{1};
    SBMAMRGhostSampler* ghost_sampler{nullptr};
    bool timed_coarse_fill{false};
    bool per_component_coarse_fill{true};
    SBMAMRGhostSampler* secondary_ghost_sampler{nullptr};
    bool check_split_ghost_values{false};
    bool inject_coarse_store_fault{false};
};

struct SBMMixingOperands {
    const amrex::MultiFab* turbulent_diffusivity{nullptr};
    atmsim_ancillary::DiffusionMetricFields metrics;
    const amrex::MultiFab* z_cc_field{nullptr};
};

class SBMSpectralDriver;

[[nodiscard]] SBMMixingOperands build_mixing_operands (
    const SBMSpectralDriver& transport,
    const amrex::MultiFab* turbulent_diffusivity,
    const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
    const amrex::MultiFab* ax,
    const amrex::MultiFab* ay,
    const amrex::Real* stretch_dz_ptr,
    const amrex::MultiFab* z_node_heights = nullptr,
    const amrex::MultiFab* z_cc_field = nullptr);

struct TerrainMixingVerdict {
    bool accept{false};
    bool match{true};
};

class SBMSpectralDriver
{
  public:
    static constexpr int default_bundle_limit_per_chunk = 16;

    explicit SBMSpectralDriver (const SBMSchema& layout,
                           int level_total,
                           int groups_per_chunk_cap = default_bundle_limit_per_chunk,
                           bool retain_spectral_ledger = true);
    ~SBMSpectralDriver ();
    SBMSpectralDriver (const SBMSpectralDriver&) = delete;
    SBMSpectralDriver& operator= (const SBMSpectralDriver&) = delete;

    void define (int level,
                 const amrex::BoxArray& cell_grids,
                 const amrex::DistributionMapping& dm);
    bool recompute_level_measure (int level,
                                 const amrex::MultiFab& detJ,
                                 const amrex::MultiFab& mx,
                                 const amrex::MultiFab& my,
                                 std::string& diagnostic);

    void bind_amr_flux_registers (int level,
                                 SBMAMRSeamLedger* coarse_side_ledger,
                                 SBMAMRSeamLedger* as_fine);
    void bind_edge_config (const SBMDomainFaceConfig& config);
    [[nodiscard]] const SBMDomainFaceConfig& domain_edge_config () const noexcept
    { return m_edge_config; }
    [[nodiscard]] const SBMBoundaryBudget& boundary_tally () const noexcept
    { return m_edge_ledger; }
    void restore_boundary_tally (const SBMBoundaryBudget& flux_tally);
    void configure_particle_mixing (const ParticleExchangeConfig& config,
                              atmsim_ancillary::DiffusionGrid mesh,
                              TerrainMixingVerdict terrain = {});
    [[nodiscard]] const ParticleExchangeConfig& mixing_config () const noexcept
    { return m_mix_config; }
    [[nodiscard]] bool has_particle_mixing () const noexcept
    { return m_mix_config.policy != ParticleExchangePolicy::None; }
    [[nodiscard]] atmsim_ancillary::DiffusionGrid diffusion_grid_kind () const noexcept
    { return m_mix_grid; }
    [[nodiscard]] bool validate_terrain_mesh (int level, const amrex::MultiFab& z_node_heights,
                                               std::string& reason) const;
    bool open_physical_step (int level, double step_t_begin, double step_stop_time,
                              std::string& diagnostic);
    bool commit_physical_step (int level, double step_t_begin, double step_stop_time,
                               std::string& diagnostic);

    void integrate_host_stage (int level,
                                  atmsim_ancillary::HostTimeScheme method,
                                  int stage,
                                  double step_t_before,
                                  double stage_in_time,
                                  double stage_out_time,
                                  double host_stage_dt,
                                  SBMLevelStore& state_registry,
                                  const amrex::MultiFab& cons_state_old,
                                  const amrex::MultiFab& cons_state_new,
                                  amrex::MultiFab& cons_stage_data,
                                  const amrex::MultiFab& mean_xmom,
                                  const amrex::MultiFab& mean_ymom,
                                  const amrex::MultiFab& mean_zmom,
                                  const amrex::Geometry& geometry,
                                  int cloud_state_index,
                                  int rain_state_index,
                                  const SBMAMRCoarseSnapshot* parent = nullptr,
                                  const SBMMixingOperands* mixing = nullptr);

    void run_stage_update (int level,
                        atmsim_ancillary::HostTimeScheme method,
                        int stage,
                        double step_t_before,
                        double stage_in_time,
                        double stage_out_time,
                        double host_stage_dt,
                        SBMLevelStore& state_registry,
                        const amrex::MultiFab& conserved_base,
                        const amrex::MultiFab& conserved_stage_in,
                        amrex::MultiFab& conserved_stage_out,
                        const amrex::MultiFab& mean_xmom,
                        const amrex::MultiFab& mean_ymom,
                        const amrex::MultiFab& mean_zmom,
                        const amrex::Geometry& geometry,
                        int cloud_state_index,
                        int rain_state_index,
                        const SBMAMRCoarseSnapshot* parent = nullptr,
                        const SBMMixingOperands* mixing = nullptr);

    void destroy (int level);
    [[nodiscard]] int nlevels () const noexcept
    { return static_cast<int>(m_levels.size()); }
    [[nodiscard]] bool is_defined (int level) const;
    [[nodiscard]] bool is_measure_built (int level) const;
    [[nodiscard]] SBMStateValidator& intake_gate () noexcept;
    [[nodiscard]] const amrex::MultiFab& level_cell_measure (int level) const;
    [[nodiscard]] int groups_per_chunk_cap () const noexcept
    { return m_bundle_limit_per_chunk; }
    [[nodiscard]] const std::vector<ConstraintClosureBatch>& chunks () const noexcept
    { return m_closure_chunks; }
    [[nodiscard]] int widest_chunk_span () const noexcept
    { return m_chunk_component_peak; }
    [[nodiscard]] const atmsim_ancillary::StepFluxAccumulator&
    liquid_part_ledger (int level) const;
    [[nodiscard]] const atmsim_ancillary::StepFluxAccumulator& finished_flux_ledger (int level) const;
    void enable_zero_flow_checks (bool enabled) noexcept
    { m_zero_flow_checks_on = enabled; }
    [[nodiscard]] int window_limiter_active_groups () const noexcept
    { return m_window_limiter_active_bundles; }
    [[nodiscard]] bool window_limiter_altered_rate () const noexcept
    { return m_window_limiter_changed_rate; }
    [[nodiscard]] amrex::Real window_carrier_linf () const noexcept
    { return m_window_carrier_linf; }
    [[nodiscard]] amrex::Real window_accepted_rate_linf () const noexcept
    { return m_window_accepted_rate_linf; }

  private:
    struct LevelBuffers;
    struct DeviceLookupTables;

    void apply_mixing_bc ();

    const SBMSchema& m_state_plan;
    SBMCloudRainSplit m_auxiliary_mapping;
    std::vector<ConstraintBundle> m_bundles;
    PackedConstraintSet m_flat_rules;
    std::vector<CompanionSupportDescriptor> m_prop_attachments;
    std::vector<ConstraintClosureBatch> m_closure_chunks;
    int m_bundle_limit_per_chunk{default_bundle_limit_per_chunk};
    std::vector<int> m_max_rules_per_bundle;
    int m_chunk_component_peak{0};
    std::vector<std::unique_ptr<LevelBuffers>> m_levels;
    std::unique_ptr<DeviceLookupTables> m_device_tables;
    std::unique_ptr<SBMStateValidator> m_state_guard;
    SBMDomainFaceConfig m_edge_config;
    amrex::Gpu::DeviceVector<amrex::Real> m_edge_feed_device;
    SBMBoundaryBudget m_edge_ledger;
    ParticleExchangeConfig m_mix_config;
    atmsim_ancillary::DiffusionGrid m_mix_grid{atmsim_ancillary::DiffusionGrid::UniformSpacing};
    bool m_terrain_agrees{true};
    amrex::Gpu::DeviceVector<amrex::BCRec> m_mix_bc_device;
    bool m_retain_spectral_ledger{true};
    bool m_zero_flow_checks_on{false};
    std::array<bool, 2> m_split_ghost_audited{};
    bool m_host_stepper_logged{false};
    int m_window_limiter_active_bundles{0};
    bool m_window_limiter_changed_rate{false};
    amrex::Real m_window_carrier_linf{amrex::Real(0.0)};
    amrex::Real m_window_accepted_rate_linf{amrex::Real(0.0)};
};

}

#endif
