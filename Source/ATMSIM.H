#ifndef ATMSIM_H_
#define ATMSIM_H_

#include <algorithm>
#include <string>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <AMReX_AmrCore.H>
#include <AMReX_BCRec.H>
#include <AMReX_Print.H>

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_VisMF.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_YAFluxRegister.H>
#include <AMReX_ErrorList.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_EBMultiFabUtil.H>
#include <AMReX_TableData.H>

#include <ATMSIM_EMBBOUND.H>
#include "CaseSetup/ATMSIM_ScalarBudgetLedger.H"
#include "CaseSetup/ATMSIM_CloudChamber.H"


#ifdef AMREX_MEM_PROFILING
#include <AMReX_MemProfiler.H>
#endif

#include "AtmSim_ProbCommon.H"

#include <AtmSim_NumConst.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_StateData.H>
#include <AtmSim_RefineRule.H>
#include <AtmSim_TerrainShading.H>
#include <AtmSim_OutputSelect.H>
#include <AtmSim_RefStateParams.H>
#include <AtmSim_TurbPerturb.H>
#include <AtmSim_SoundingInput.H>
#include <AtmSim_ForcingData.H>
#include <AtmSim_SpongeInput.H>
#include <AtmSim_SurfaceFluxLayer.H>
#include <AtmSim_DeriveFields.H>
#include <AtmSim_BoundaryPlaneReader.H>
#include <AtmSim_BoundaryPlaneWriter.H>
#include <ATMSIM_MultirateStepper.H>
#include <AtmSim_PhysBCFunctor.H>
#include <AtmSim_WallScalarRule.H>
#include <AtmSim_FillPatcher.H>
#include <AtmSim_SampleBuffer.H>
#include <AtmSim_StationLog.H>
#include <AtmSim_ObsRelax.H>
#include <AtmSim_CanopyDrag.H>
#include <AtmSim_TracerSource.H>
#include <AtmSim_ImmersedFaceSet.H>
#include <AtmSim_RunRecord.H>

#include "AtmSim_ParticleRegistry.H"

#include "ATMSIM_GridMicrophysics.H"
#include "AtmSim_LagrangianMicrophysics.H"
#include "AtmSim_LandSurface.H"
#include "ATMSIM_CityCanopy.H"
#include "ATMSIM_RadTransferDriver.H"
#include "AtmSim_ForceRestoreRadiation.H"
#include "ATMSIM_MesoSurfaceFields.H"
#include "ATMSIM_Snapshot2DCloudOptics.H"
#include "ATMSIM_Snapshot2DCloudyPBL.H"

#include "ATMSIM_WindPark.H"
#include <AtmSim_SurfaceForcer.H>

#include <AtmSim_RadiationIface.H>
#include <AtmSim_RadiationSimple.H>

#include "ATMSIM_ShocDriver.H"
#include "ATMSIM_MYNNEDMFState.H"
#include "AncillaryState/ATMSIM_AncillaryInertTracer.H"

#include <iostream>

#ifdef AMREX_LAZY
#include <AMReX_Lazy.H>
#endif

#ifndef AMREX_USE_MPI
using amrex::MPI_COMM_WORLD;
using amrex::MPI_Comm;
#endif


namespace plotfile_slab { struct Diag2DOutputDescriptor; }
namespace atmsim_checkpoint_surface_temperature { struct GroundTempRemapPlan; }
namespace atmsim_sbm {
class SBMAMRSeamLedger;
class SBMLevelStore;
class SBMSpectralDriver;
}


class ATMSIM
    : public amrex::AmrCore
{
public:


    ATMSIM ();
    ~ATMSIM () override;

    void ATMSIM_common_init ();

    ATMSIM (ATMSIM&&)  noexcept = delete;

    ATMSIM& operator= (ATMSIM&& other)  noexcept = delete;

    ATMSIM (const ATMSIM& other) = delete;
    ATMSIM& operator= (const ATMSIM& other) = delete;

    void Evolve ();
    double AdvanceSingleStep (double time, double requested_timestep);

    void SetAtmosOceanLink (bool driver_coupling_on,
                                              bool two_way_coupling_on,
                                              bool state_contract_on);
    void SetOceanStateContract (bool state_contract_on);
    void FetchOceanToAtmosSurfaceGrid (amrex::BoxArray& ba,
                                       amrex::DistributionMapping& dm);
    void FetchOceanToAtmosCenterCoords (const amrex::MultiFab*& cc_longitude,
                                          const amrex::MultiFab*& north_cc) const;

    void FetchLandFlags (const amrex::iMultiFab*& land_flag) const;

    void EnableExternalWaves ();
    [[nodiscard]] bool ExternalWavesActive () const { return m_driver_provides_waves; }

    void SetWaveInputs (const amrex::MultiFab& hs, const amrex::MultiFab& wave_length_field);

    void FetchWaveFields (const amrex::MultiFab*& hs, const amrex::MultiFab*& wave_length_field) const;

    void DeriveWaveWindForcing (amrex::MultiFab& wind_speed_mf, amrex::MultiFab& wind_bearing_mf) const;

    [[nodiscard]] bool HasActiveRadiation () const {
        return (!rad_flux_mf.empty() && rad_flux_mf[0] != nullptr) &&
               (solveConfig.radiation_type != RadiationKind::Simple);
    }

    [[nodiscard]] bool HasCondensateSpecies () const {
        return (solveConfig.moist_physics_kind != MoistureScheme::None) &&
               (solveConfig.humid_indices.qc != -1 ||
                solveConfig.humid_indices.qi != -1);
    }

    void ListFillableOceanLanes (bool fill_contract_flag,
                                       amrex::Vector<int>& lane_fill_flags) const;

    void FillCouplingStates (amrex::Vector<amrex::MultiFab*>& states, double time,
                                const amrex::MultiFab& interp_wgt_mf,
                                const amrex::iMultiFab& source_index_map,
                                int max_stencil_size,
                                const amrex::MultiFab* remap_dest_mask = nullptr);
    void ImposeSeaSurfaceState (const amrex::Vector<amrex::MultiFab*>& state,
                                 double time,
                                 const amrex::iMultiFab* atmsim_coverage = nullptr);

    void ErrorEst (int lev, amrex::TagBoxArray& tags, amrex::Real time, int ngrow) override;

    void regrid (int lbase, amrex::Real time, bool initial = false) override;

    bool fill_refinement_field (int levc, const std::string& field, amrex::Real time,
                            amrex::MultiFab& mf, amrex::TagBoxArray& tags);

    void load_refine_box   (std::string& refine_key_prefix, int& refine_box_index, amrex::RealBox& real_box);
    void refine_box_shift     (const std::string& refine_key_prefix, const double time,
                                    amrex::Real& offset_x, amrex::Real& offset_y);

    void CycloneTracker (int lev,
                           double time,
                           const amrex::MultiFab& cell_center_velocity,
                           const amrex::Real wind_mag_thresh,
                           amrex::TagBoxArray* tags = nullptr);

    bool LocateInitialCycloneCenter (int lev,
                         const amrex::MultiFab& cell_center_velocity,
                         const amrex::Real wind_mag_thresh,
                         amrex::Real& vortex_center_x, amrex::Real& vortex_center_y);

    amrex::Vector<std::array<amrex::Real, 2>> cyclone_track_xy;
    amrex::Vector<std::array<amrex::Real, 2>> cyclone_eye_track_xy,
                                              cyclone_eye_track_latlon,
                                              cyclone_maxvel_vs_time,
                                              cyclone_minpressure_vs_time,
                                              cyclone_tracker_circle,
                                              cyclone_surface_fluxes_vs_time;
    amrex::Vector<amrex::MultiFab> wx_fcst_data_1, wx_fcst_data_2;
    amrex::Vector<amrex::Vector<amrex::MultiFab>> forecast_buffer_1,
                                                  forecast_buffer_2,
                                                  forecast_buffer_interp;
    amrex::Vector<amrex::MultiFab> sfc_state_a,
                                   sfc_state_b,
                                   sfc_state_mid;

    amrex::Vector<amrex::Vector<amrex::MultiFab>> background_states;

    amrex::Vector<amrex::MultiFab> mfs_surface_fluxes;

    std::string MakeVortexTrackFilename (int nstep);
    std::string MakeVortexTrackFilename_Circle (int nstep);
    std::string MakeVortexTrackFilename_xy (int nstep);
    std::string MakeVortexTrackFilename_latlon (int nstep);
    std::string MakeVortexTrackFilename_maxvel (int nstep);
    std::string MakeVortexTrackFilename_minpressure (int nstep);
    std::string MakeVortexTrackFilename_surface_fluxes (int nstep);

    void SaveVTKPolyline (const std::string& filename,
                           const amrex::Vector<std::array<amrex::Real, 2>>& xy_points);

    void SaveLinePlot (const std::string& filename,
                        amrex::Vector<std::array<amrex::Real, 2>>& xy_points);

    void CycloneEyeTracker (const SolverSettings& solveConfig,
                              const amrex::MultiFab& mf_cc_velocity,
                              int& cyclone_eye_i_glob,
                              int& cyclone_eye_j_glob,
                              amrex::Real& cyclone_eye_latitude,
                              amrex::Real& cyclone_eye_longitude);

    void CycloneEyeTrackerInitial (const SolverSettings& sc,
                                     const amrex::Geometry& geom,
                                     const amrex::Vector<amrex::MultiFab>& S_data,
                                     int& cyclone_eye_i_glob,
                                     int& cyclone_eye_j_glob,
                                     amrex::Real& cyclone_eye_latitude,
                                     amrex::Real& cyclone_eye_longitude);

    void CycloneEyeTrackerNotInitial (const SolverSettings& sc,
                                        const amrex::Geometry& geom,
                                        const amrex::MultiFab& mf_cc_velocity,
                                        const amrex::Vector<amrex::MultiFab>& S_data,
                                        int& cyclone_eye_i_glob,
                                        int& cyclone_eye_j_glob,
                                        amrex::Real& cyclone_eye_latitude,
                                        amrex::Real& cyclone_eye_longitude);

    void LocateGlobalMinimum (const SolverSettings& sc,
                                   const amrex::Geometry& geom,
                                   const amrex::Vector<amrex::MultiFab>& S_data,
                                   amrex::Real* d_lowest_value_ptr,
                                   int* d_lowest_i_ptr,
                                   int* d_lowest_j_ptr,
                                   amrex::Real& reduced_min_value,
                                   int& reduced_min_i,
                                   int& reduced_min_j,
                                   amrex::Real& cyclone_eye_latitude,
                                   amrex::Real& cyclone_eye_longitude);

    void CycloneMaxVelTracker (const amrex::Geometry& geom,
                                 const amrex::MultiFab& mf_cc_velocity,
                                 const double& time);

    void CycloneMinPressureTracker (MoistureScheme moist_physics_kind,
                                      const amrex::Geometry& geom,
                                      const amrex::MultiFab& mf_conserved_fields,
                                      const double& time);

    void CycloneSurfaceFluxesTracker (const int& cyclone_eye_i_glob,
                                        const int& cyclone_eye_j_glob,
                                        const amrex::Real& cyclone_eye_latitude,
                                        const amrex::Real& cyclone_eye_longitude,
                                        const amrex::Real time);

    void CycloneTrackerCircle ();

    void ReadVortexTrackRestart ();

    void InitData ();

    void PrepareInitialState_pre ();

    void InitData_post ();
    void validate_boundary_file_faces ();

    void ResampleSurfaceArrays (int lev, const amrex::BoxArray& plane_grids_2d, const amrex::DistributionMapping& plane_distribution_2d);

    void ResampleSurfaceTimeSlice (int lev, int n,
                            amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>& level_field_table,
                            const amrex::BoxArray& plane_grids_2d, const amrex::DistributionMapping& plane_distribution_2d);

    void resample_mapfac_from_coarse (int lev);

    void resample_psfc_from_coarse (int lev);

    void resample_land_masks_from_coarse (int lev);

    bool has_dedicated_init_file (int lev) const;

    int init_data_count (int lev) const;

    void init_nest_start_list ();

    bool nest_has_begun (int lev, int i, double t) const;

    bool nest_start_pending (int lev, double t) const;

    bool any_nest_launch_pending (double t) const;

    void flag_started_nest_regions ();

    std::string pending_nest_path (int lo_bound_idx, int hi_bound_idx) const;

    bool has_own_lower_input (int lev) const;

    void PopulateCoarseFineHaloForImplicit (int lev, double time,
                                          amrex::MultiFab& cons,
                                          const amrex::Vector<int>& state_comp_ids,
                                          const amrex::Vector<amrex::MultiFab*>& mom);

    void AccumulateImplicitVerticalFluxes (int level, int nrk, amrex::Real slow_stage_dt,
                                               const amrex::MultiFab& cons,
                                               const amrex::Vector<int>& comps,
                                               amrex::YAFluxRegister* fr_as_crse,
                                               amrex::YAFluxRegister* fr_as_fine);

    struct CoarseFineFluxArchive {
        amrex::BoxArray fba;
        amrex::DistributionMapping fdm;
        amrex::Array<amrex::BoxArray, AMREX_SPACEDIM> sba;
        amrex::Array<amrex::DistributionMapping, AMREX_SPACEDIM> sdm;
        amrex::Array<amrex::Vector<int>, AMREX_SPACEDIM> strip_box_idx;
        amrex::Array<amrex::Vector<amrex::Box>, AMREX_SPACEDIM> strip_face_boxes;
        amrex::Array<amrex::Vector<amrex::MultiFab>, AMREX_SPACEDIM> flux;
        amrex::Vector<amrex::MultiFab> rho_zface_store;
        amrex::Vector<amrex::Real> time;
        bool complete = false;
        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> tgt;
        amrex::MultiFab tgt_vface_mf;
        amrex::Array<amrex::BoxArray, 2> cba;
        amrex::Array<amrex::Vector<int>, 2> strip_side_idx;
        amrex::Array<amrex::Vector<amrex::MultiFab>, 2> cell;
        amrex::Vector<double> sub_times;
        bool record_is_filled = false;
        bool uses_substeps = false;
        amrex::Array<amrex::MultiFab, 2> applied;
        amrex::Array<amrex::MultiFab, 2> cmp;
    };

    CoarseFineFluxArchive& iface_flux_log (int lev);

    void iface_flux_log_targets (int lev, amrex::Real t_begin_val, amrex::Real t_finish);

    void iface_momentum_pressure_grad (int lev, double rk_stage_time, const amrex::MultiFab& cons,
                                 const amrex::MultiFab& base, amrex::Vector<amrex::MultiFab>& pressure_grad_set,
                                 bool final_stage_flag, bool substeps, double t_steps_now, double step_duration);
    void iface_momentum_target_set (int lev, double rk_stage_time, double t_substep, double fast_timestep,
                                   bool extrap, amrex::Real damp_coef, bool final_stage_flag);
    void iface_momentum_applied_log (int crse_lev, const amrex::MultiFab& cons);
    void iface_momentum_snapshot_store (int crse_lev, const amrex::BoxArray& cba,
                                 const amrex::DistributionMapping& sdm, amrex::MultiFab& out,
                                 const amrex::MultiFab& cons);

    void SaveMyEBSurface ();

    void evaluate_flux_divergence (int lev, amrex::MultiFab& rhs,
                             amrex::Array<amrex::MultiFab const*,AMREX_SPACEDIM> rho0_face_const,
                             amrex::MultiFab const& mf_scale_x, amrex::MultiFab const& mf_scale_y,
                             amrex::MultiFab const& mf_v_xface, amrex::MultiFab const& mf_u_yface,
                             amrex::MultiFab const& xarea_in, amrex::MultiFab const& yarea_in,
                             amrex::MultiFab const& jacobian_det_in,
                             amrex::Geometry const& level_geometry);

    bool any_mapfac_not_unity (int lev) const;

    bool requires_terrain_solver (int lev) const;

    void enforce_initial_divergence_free (int lev, double time, double dt);
    void apply_momentum_projection (int lev, double proj_time, double step_size, amrex::Vector<amrex::MultiFab >& vars,
                          bool enable_drag_projection);

    void make_immersed_projection_sigma (int lev, amrex::Real step_size, amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>& sigma);

    void seam_zface_coarse_at (int lev, double tc, bool rho_is_conserved,
                             const amrex::MultiFab& pz, const amrex::MultiFab& pmu, const amrex::MultiFab& pmv,
                             amrex::MultiFab& cOm, amrex::MultiFab& cRu, amrex::MultiFab& cRv);
    bool seam_zface_coarse_data (int lev, double time, bool rho_is_conserved,
                               amrex::MultiFab& contra_zvel_mf, amrex::MultiFab& rhou_grid, amrex::MultiFab& rhov_grid,
                               amrex::Vector<int>& strip_box_idx);
    void set_seam_zghost_projection (int lev, double time, amrex::MultiFab& xmom, amrex::MultiFab& ymom,
                                   amrex::MultiFab& contra_zvel_mf, amrex::Vector<int>& strip_box_idx);
    void set_seam_zface_omega (int lev, amrex::MultiFab& omega, const amrex::MultiFab& contra_zvel_mf,
                             const amrex::Vector<int>& strip_box_idx);
    bool seam_interp_mass_flux (int lev) const;
    bool seam_flat_mapfac (int lev) const;
    void RegisterCoarseMomentumSeam (int levc, const amrex::MultiFab& xold, const amrex::MultiFab& x_next,
                                   const amrex::MultiFab& y_prev, const amrex::MultiFab& y_next,
                                   const amrex::Vector<double>& times);
    void RegisterCoarseZMomentumSeam (int levc, const amrex::MultiFab& w_prev, const amrex::MultiFab& w_next,
                                    const amrex::Vector<double>& times);
    bool seam_anelastic_flux_match (int lev) const;
    void seam_anelastic_record (int levc, int nrk);
    void seam_anelastic_stage_registration (int lev, int nrk);
    void restrict_mass_flux_to_coarse (int crse_lev);
    bool seam_anelastic_stage1 (int lev) const;
    amrex::Vector<int> m_coarse_fine_first_stage;
    amrex::Vector<amrex::Array<amrex::MultiFab, 2>> m_coarse_fine_stage_flux;
    amrex::Vector<amrex::MultiFab> m_coarse_fine_vert_flux;
    void FillSetHorizontalMomentaSeam (int lev, double time, amrex::MultiFab& xmom, amrex::MultiFab& ymom);
    void FillSetZMomentumSeam (int lev, double time, amrex::MultiFab& zmom);
    void set_cf_fill_flag (int lev, bool on);
    void flag_iface_mismatch (int lev);
    void FillSetMomentaSeam (int lev, double time, amrex::MultiFab& xmom, amrex::MultiFab& ymom,
                           amrex::MultiFab& zmom);
    void fill_ground_nodes (int lev, amrex::MultiFab& znd_surf_mf);
    amrex::Gpu::DeviceVector<amrex::Real> extract_sub_dz (int lev, const amrex::Box& subdomain);

    void project_velocity_thin_body (int lev, double dt, amrex::Vector<amrex::MultiFab >& vars);

    void solve_wall_dist (int lev);

    void compute_wall_dist (int lev);
    void mark_ib_wall_faces_lev (int lev);

    void partition_boxes_into_bins (const amrex::BoxList& ba, amrex::Vector<amrex::BoxArray>& bins);

    void solve_terrain_system (int lev, const amrex::Box& subdomain,
                                  amrex::MultiFab& rhs, amrex::MultiFab& p,
                                  amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>& fluxes,
                                  amrex::MultiFab& xarea_sub, amrex::MultiFab& yarea_sub,
                                  amrex::MultiFab& zarea_sub,
                                  amrex::MultiFab& jacobian_det_sub, amrex::MultiFab& znd_sub_mf,
                                  bool use_gmres);
    void solve_flat_mlmg (int lev, const amrex::Box& subdomain,
                               amrex::MultiFab& rhs, amrex::MultiFab& phi,
                               amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>& fluxes,
                               const amrex::MultiFab& xarea_sub, const amrex::MultiFab& yarea_sub,
                               const amrex::MultiFab& zarea_sub,
                               const amrex::MultiFab& jacobian_det_sub, const amrex::MultiFab& znd_sub_mf);
    void solve_immersed_gmres (int lev, const amrex::Box& subdomain,
                              amrex::MultiFab& rhs, amrex::MultiFab& phi,
                              amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>& fluxes,
                              amrex::Array<amrex::MultiFab const*,AMREX_SPACEDIM> const& sigma);
    void solve_if_mlmg (int lev, amrex::Vector<amrex::MultiFab>& rhs, amrex::Vector<amrex::MultiFab>& phi,
                             amrex::Vector<amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>>& fluxes,
                             amrex::Array<amrex::MultiFab const*,AMREX_SPACEDIM> const& sigma);
    void solve_with_krylov (int lev, const amrex::Box& subdomain,
                           amrex::MultiFab& rhs, amrex::MultiFab& p,
                           amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>& fluxes,
                           amrex::MultiFab& xarea_sub, amrex::MultiFab& yarea_sub,
                           amrex::MultiFab& zarea_sub,
                           amrex::MultiFab&  , amrex::MultiFab& znd_sub_mf,
                           const amrex::MultiFab& sub_u_xface, const amrex::MultiFab& sub_v_yface);

    void ApplyPhiBoundary (int lev, amrex::MultiFab& phi, const amrex::Box& subdomain,
                         bool terr_extrap_flag = false);

    void seed_level_state (int lev, double time);

    void restart ();

    void find_nans_in_state (amrex::MultiFab const& S);
    void find_nans_in_velocities (amrex::MultiFab const& xvel, amrex::MultiFab const& yvel, amrex::MultiFab const& zvel);
    void scan_negative_theta (amrex::MultiFab& S);
    void scan_low_temperature       (amrex::MultiFab& S);

    void report_peak_pressure_gradient (int lev);

    void report_peak_buoyancy_gradp (int lev);

    void validate_grid_kind (int lev);

    bool plotDueNow (double cur_time, const int nstep, const int plot_int,
                   const double plot_per, const double dt_0, double& recent_file_time);

    [[nodiscard]] bool rad_needs_interp_lev (int lev) const;

    [[nodiscard]] bool ebal_runs_on (int lev) const;

    bool fill_ebal_nest_forcing (int lev);

    void validate_radiation_grids (int lev, const amrex::BoxArray& ba);

    void validate_ibebal_level_grid (int lev, const amrex::BoxArray& ba) const;

    void fill_ebal_from_coarse (int lev);

    void init_ebal_skin_from_file (int lev);

    void init_ebal_t_deep_from_file (int lev);

    void init_ebal_soil_moisture_from_file (int lev);

    [[nodiscard]] EBALSurfaceMaps ebal_sfc_maps (int lev) const;

    void apply_ebal_surface_maps (int lev);

    void init_ebal_surface_maps (int lev);

    [[nodiscard]] EBALTypeMaps ebal_type_maps (int lev) const;

    void init_ebal_type_maps (int lev);

    amrex::MultiFab apply_ebal_roughness_map (int lev);

    void set_sfc_layer_snow_z0 (int lev, bool restart_just_done = false);

    void init_ebal_roughness_map (int lev);

    void set_sfc_layer_skin (int lev);

    void validate_ebal_surface_layer ();

    bool m_ebal_surface_layer_checked = false;

    amrex::Vector<int> m_snow_z0_flags;

    amrex::Vector<int> m_surface_unlinked_warned;

    amrex::Vector<int> m_radiation_zlimit_warned;

    void ebal_sfc_layer_fluxes (int lev,
                                   const amrex::MultiFab*& sens_flux_out,
                                   const amrex::MultiFab*& evap_flux_ptr) const;

    void collect_surface_fluxes (int lev,
                               const amrex::MultiFab*& sens_flux_out,
                               const amrex::MultiFab*& evap_flux_ptr) const;

    void post_timestep (int nstep, double time, double dt_lev);

    void sync_with_finer (int lev);

    void sbm_qual_seed_profile (int lev);
    void sbm_qual_log_inventory ();
    void sbm_qual_verify_step (int nstep, amrex::Real max_abs_correction,
                                       std::uint64_t fixup_calls,
                                       std::uint64_t fixup_syncs);
    void sbm_qual_verify_regrid (int lev, amrex::Long cells,
                                         amrex::Long retained,
                                         amrex::Long prolong_count,
                                         amrex::Long released,
                                         const std::vector<amrex::Real>& pre_regrid_totals,
                                         const std::vector<std::uint64_t>& memory_by_phase);
    [[nodiscard]] std::vector<amrex::Real>
    sbm_qual_total_inventory () const;

    [[nodiscard]] std::vector<amrex::Real> sbm_total_inventory () const;
    void log_sbm_budget_ref ();
    void verify_sbm_budget (int nstep);

    void SaveAtIntermediateTime (int nstep, double time);

    void SaveAtFinalTime ();

    void tally_integrated_quantities (double time);
    void tally_derived_quantities (double time);
    void tally_energy_quantities (double time);
    void tally_acoustic_energy (double time);

    void dump_1D_profiles (double time);
    void dump_1D_profiles_stag (double time);

    void dump_bndry_planes (int step, double time);

    amrex::Real cloud_coverage (double time);

    void PopulateBoundaryCellVels (amrex::MultiFab& mf_cc_velocity, amrex::Geometry& lev_geom);

    void drive_line_sampler (LineProbeSet& line_sampler_ref);
    amrex::Vector<const amrex::MultiFab*> sampler_volfrac_mf () const;
    amrex::Vector<const amrex::MultiFab*> sampler_ground_mf (const LineProbeSet& line_sampler_ref);

    void compute_diag_profiles (double time,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_u   , amrex::Gpu::HostVector<amrex::Real>& level_mean_v,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_w   , amrex::Gpu::HostVector<amrex::Real>& level_mean_air_density,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_theta  , amrex::Gpu::HostVector<amrex::Real>& horiz_mean_sgs_energy,
                               amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_mom_diff , amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_heat_diff,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_vapor  , amrex::Gpu::HostVector<amrex::Real>& level_mean_cloud,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_rain  ,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_w_vapor_flux , amrex::Gpu::HostVector<amrex::Real>& level_mean_w_cloud_flux,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_w_rain_flux ,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_ice  , amrex::Gpu::HostVector<amrex::Real>& level_mean_snow,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_graupel  ,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_u_variance  , amrex::Gpu::HostVector<amrex::Real>& level_mean_u_v_cov,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_u_w_cov,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_v_variance  , amrex::Gpu::HostVector<amrex::Real>& level_mean_v_w_cov,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_w_variance,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_u_theta_flux , amrex::Gpu::HostVector<amrex::Real>& level_mean_v_theta_flux,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_w_theta_flux, amrex::Gpu::HostVector<amrex::Real>& level_mean_theta_variance,
                               amrex::Gpu::HostVector<amrex::Real>& horiz_mean_tke_flux_x, amrex::Gpu::HostVector<amrex::Real>& horiz_mean_tke_flux_y,
                               amrex::Gpu::HostVector<amrex::Real>& horiz_mean_tke_flux_z,
                               amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure,
                               amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure_flux_x, amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure_flux_y,
                               amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure_flux_z, amrex::Gpu::HostVector<amrex::Real>& level_mean_w_vtheta_flux,
                               amrex::Gpu::HostVector<amrex::Real>& level_mean_vtheta);
    void compute_diag_profiles_stag (double time,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_u   , amrex::Gpu::HostVector<amrex::Real>& level_mean_v,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_w   , amrex::Gpu::HostVector<amrex::Real>& level_mean_air_density,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_theta  , amrex::Gpu::HostVector<amrex::Real>& horiz_mean_sgs_energy,
                                    amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_mom_diff , amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_heat_diff,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_vapor  , amrex::Gpu::HostVector<amrex::Real>& level_mean_cloud,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_rain  ,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_w_vapor_flux , amrex::Gpu::HostVector<amrex::Real>& level_mean_w_cloud_flux,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_w_rain_flux ,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_ice  , amrex::Gpu::HostVector<amrex::Real>& level_mean_snow,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_graupel  ,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_u_variance  , amrex::Gpu::HostVector<amrex::Real>& level_mean_u_v_cov,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_u_w_cov,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_v_variance  , amrex::Gpu::HostVector<amrex::Real>& level_mean_v_w_cov,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_w_variance,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_u_theta_flux , amrex::Gpu::HostVector<amrex::Real>& level_mean_v_theta_flux,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_w_theta_flux, amrex::Gpu::HostVector<amrex::Real>& level_mean_theta_variance,
                                    amrex::Gpu::HostVector<amrex::Real>& horiz_mean_tke_flux_x, amrex::Gpu::HostVector<amrex::Real>& horiz_mean_tke_flux_y,
                                    amrex::Gpu::HostVector<amrex::Real>& horiz_mean_tke_flux_z,
                                    amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure,
                                    amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure_flux_x, amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure_flux_y,
                                    amrex::Gpu::HostVector<amrex::Real>& horiz_mean_pressure_flux_z, amrex::Gpu::HostVector<amrex::Real>& level_mean_w_vtheta_flux,
                                    amrex::Gpu::HostVector<amrex::Real>& level_mean_vtheta);

    void compute_stress_profiles (amrex::Gpu::HostVector<amrex::Real>& level_mean_stress11, amrex::Gpu::HostVector<amrex::Real>& level_mean_stress12,
                                 amrex::Gpu::HostVector<amrex::Real>& level_mean_stress13, amrex::Gpu::HostVector<amrex::Real>& level_mean_stress22,
                                 amrex::Gpu::HostVector<amrex::Real>& level_mean_stress23, amrex::Gpu::HostVector<amrex::Real>& level_mean_stress33,
                                 amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_heat_flux,  amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_scalar1_flux,
                                 amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_scalar2_flux, amrex::Gpu::HostVector<amrex::Real>& horiz_mean_dissipation);
    void compute_stress_profiles_stag (amrex::Gpu::HostVector<amrex::Real>& level_mean_stress11, amrex::Gpu::HostVector<amrex::Real>& level_mean_stress12,
                                      amrex::Gpu::HostVector<amrex::Real>& level_mean_stress13, amrex::Gpu::HostVector<amrex::Real>& level_mean_stress22,
                                      amrex::Gpu::HostVector<amrex::Real>& level_mean_stress23, amrex::Gpu::HostVector<amrex::Real>& level_mean_stress33,
                                      amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_heat_flux,  amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_scalar1_flux,
                                      amrex::Gpu::HostVector<amrex::Real>& horiz_mean_vert_scalar2_flux, amrex::Gpu::HostVector<amrex::Real>& horiz_mean_dissipation);

    void compute_tendency_profiles_stag (amrex::Gpu::HostVector<amrex::Real>& level_mean_temperature_tendency,  amrex::Gpu::HostVector<amrex::Real>& level_mean_moisture_tendency,
                                       amrex::Gpu::HostVector<amrex::Real>& level_mean_subsidence,   amrex::Gpu::HostVector<amrex::Real>& level_mean_theta_tendency,
                                       amrex::Gpu::HostVector<amrex::Real>& level_mean_moist_heat_tendency, amrex::Gpu::HostVector<amrex::Real>& level_mean_vtheta_tendency,
                                       amrex::Gpu::HostVector<amrex::Real>& level_mean_vapor_tendency, amrex::Gpu::HostVector<amrex::Real>& level_mean_cloud_vtendency,
                                       amrex::Gpu::HostVector<amrex::Real>& level_mean_temp_nudge, amrex::Gpu::HostVector<amrex::Real>& level_mean_moisture_nudge,
                                       amrex::Gpu::HostVector<amrex::Real>& level_mean_u_nudge, amrex::Gpu::HostVector<amrex::Real>& level_mean_v_nudge);

    amrex::Real
    densWeightedSumMF (int lev, const amrex::MultiFab& mf, int comp,
                 const amrex::MultiFab& dJ, const amrex::MultiFab& mfx, const amrex::MultiFab& mfy,
                 bool uncovered_cells_only, bool local = true);

    void
    densWeightedColSum (int lev, const amrex::MultiFab& mf, int comp,
                     amrex::MultiFab& mf_column_total, const amrex::MultiFab& dJ);

    static bool interval_action_due (int nstep, double time, double dt,
                                       int action_step_gap, double action_time_gap,
                                       double action_begin_time = 0.0);

    void MakeNewLevelFromCoarse (int lev, amrex::Real time, const amrex::BoxArray& ba,
                                 const amrex::DistributionMapping& dm) override;

    void RemakeLevel (int lev, amrex::Real time, const amrex::BoxArray& ba,
                      const amrex::DistributionMapping& dm) override;

    void ClearLevel (int lev) override;

    void MakeNewLevelFromScratch (int lev, amrex::Real time, const amrex::BoxArray& ba,
                                  const amrex::DistributionMapping& dm) override;

    struct TimeStepEstimate {
        double courant_rate = 0.0;
        double timestep_est_acoustic = 0.0;
        amrex::Real sbm_outflow_rate   = amrex::Real(0.0);
        bool        sbm_mix_active = false;
        double      wall_dt_limit    = std::numeric_limits<double>::infinity();
        amrex::Real wall_rate_val  = amrex::Real(0.0);
    };

    double estTimeStep (int lev, long& fast_substep_ratio, TimeStepEstimate& info,
                        const amrex::MultiFab* sbm_mix_density_mf,
                        bool courant_rate_only = false) const;

    bool VerifyFixedDtCourantLimit (const amrex::Vector<double>& courant_rate, int lev_min, bool regrid_just_done);

    void VerifyFixedDtCourantLimitAfterRegrid (int lev);

    void VerifyFixedDtBounds (int lev, const TimeStepEstimate& info) const;

    void DeriveSubcycleFactor (int lev, double timestep_est_comp_T, long& fast_substep_ratio) const;

    void EstimateDiffusionRates (int lev, amrex::Real& diff_rate_mom, amrex::Real& diff_rate_scal) const;

    void LogTerrainSlope (int lev, bool force);

    void ValidateBetaSFactor (int lev);

    amrex::Real FindMaxTerrainSlope (int lev);

    void FlagSlopeAtOpenFaces (int lev);

    void wave_wind_forcing (int lev, amrex::MultiFab& wind_speed_mf, amrex::MultiFab& wind_bearing_mf) const;
    void store_wave_coupling_inputs (int lev, const amrex::MultiFab& hs, const amrex::MultiFab& wave_length_field);

    void advance_dynamics (int level,
                         amrex::Vector<amrex::MultiFab>& dycore_state_old,
                         amrex::Vector<amrex::MultiFab>& dycore_state_new,
                         amrex::MultiFab& xvel_prev,  amrex::MultiFab& yvel_prev,  amrex::MultiFab& zvel_prev,
                         amrex::MultiFab& xvel_next,  amrex::MultiFab& yvel_next,  amrex::MultiFab& zvel_next,
                         amrex::MultiFab& source,    amrex::MultiFab& xmom_forcing,
                         amrex::MultiFab& ymom_forcing,  amrex::MultiFab& zmom_forcing,
                         amrex::MultiFab& buoy_force,  amrex::Geometry fine_geom,
                         double dt, double time);

    void advance_cloud_processes (int lev,
                               amrex::MultiFab& state_working,
                               const double& advance_timestep,
                               const int& iteration,
                               const double& time);

    void strip_lagged_mp_heat (int lev, amrex::MultiFab& cons, const double& advance_timestep,
                                   amrex::MultiFab& theta_pre_mp);
    void apply_lagged_mp_heat (int lev, const amrex::MultiFab& cons, const double& advance_timestep,
                                const amrex::MultiFab& theta_pre_mp);

    void push_precip_totals_down (int lev);

    void advance_land_surface (int lev,
                      amrex::MultiFab& state_working,
                      amrex::MultiFab& u_lsm_in,
                      amrex::MultiFab& yvel_lsm_in,
                      const double& time,
                      const double& advance_timestep);

    void step_urban_model (int lev,
                        amrex::MultiFab& state_working,
                        amrex::MultiFab& u_wind_in,
                        amrex::MultiFab& v_wind_in,
                        const amrex::Real& advance_timestep,
                        const amrex::Geometry& geom,
                        const amrex::MultiFab* z_phys_nd,
                        amrex::MultiFab& turbDiffusivity_in);

    void advance_radiative_heating (int lev,
                            amrex::MultiFab& state_working,
                            const double& advance_timestep);

    void native_shoc_increments (int lev,
                                         amrex::MultiFab* cons,
                                         amrex::MultiFab* xvel,
                                         amrex::MultiFab* yvel,
                                         amrex::MultiFab* zvel,
                                         amrex::Real* subs_vel_raw,
                                         amrex::MultiFab* stress13_mf,
                                         amrex::MultiFab* stress23_mf,
                                         amrex::MultiFab* heat_flux_zface,
                                         amrex::MultiFab* vap_flux3,
                                         amrex::MultiFab* turbDiffusivity,
                                         amrex::MultiFab* z_phys_nd,
                                         const double& advance_timestep);

    void fill_cover_mask (int lev, amrex::MultiFab& fine_mask);

    void MakeLevelMeans ();
    void MakeComponentAverage (amrex::Vector<amrex::Real>& horiz_profile, amrex::MultiFab& S, int n);
    void compute_vertical_momentum_flux (amrex::Vector<amrex::Real>& horiz_profile);

    bool Save3DPlotFile  (int which, OutputFormat plotfile_type, amrex::Vector<std::string> plot_var_list);
    void SaveEBLevelSet ();
    void Save2DPlotFile  (int which, OutputFormat plotfile_type, amrex::Vector<std::string> plot_var_list);
    void ClearWindowAveragesAfter3DBatch (int plotfiles_done,
                                                 bool interval_stats_flushed);
    void ClearWindowAverages ();

    void SaveSubvolume (int isub, amrex::Vector<std::string> subbox_var_list);

    void SaveMultiLevelPlotfileWithTerrain (const std::string &plotfilename,
                                             int nlevels,
                                             const amrex::Vector<const amrex::MultiFab*> &mf,
                                             const amrex::Vector<const amrex::MultiFab*> &mf_nodal,
                                             const amrex::Vector<std::string> &varnames,
                                             const amrex::Vector<amrex::Geometry>& level_geometries,
                                             double time,
                                             const amrex::Vector<int> &level_steps,
                                             const amrex::Vector<amrex::IntVect>& level_refine_ratios,
                                             const std::string &versionName = "HyperCLaw-V1.1",
                                             const std::string &levelPrefix = "Level_",
                                             const std::string &mfPrefix = "Cell",
                                             const amrex::Vector<std::string>& extra_dirs = amrex::Vector<std::string>()) const;


    void SaveGenericPlotfileHeaderWithTerrain (std::ostream &HeaderFile,
                                                int nlevels,
                                                const amrex::Vector<amrex::BoxArray> &bArray,
                                                const amrex::Vector<std::string> &varnames,
                                                const amrex::Vector<amrex::Geometry>& level_geometries,
                                                double time,
                                                const amrex::Vector<int> &level_steps,
                                                const amrex::Vector<amrex::IntVect>& level_refine_ratios,
                                                const std::string &versionName,
                                                const std::string &levelPrefix,
                                                const std::string &mfPrefix) const;


    struct Field3DWorkspace
    {
        amrex::Vector<amrex::MultiFab> mf_cc_velocity;
        amrex::Vector<amrex::MultiFab> mf_cc_stress;
        amrex::Vector<amrex::MultiFab> mf_cc_forcing;
    };

    void PopulatePlot2DVars (int lev,
                         const amrex::Vector<std::string>& plot_var_list,
                         const amrex::Vector<std::string>& varnames,
                         const amrex::Vector<plotfile_slab::Diag2DOutputDescriptor>& plot_field_specs,
                         amrex::MultiFab& mf_plot_target,
                         int dst_comp_count);

    void PopulatePlot3DVars (int lev,
                         const amrex::Vector<std::string>& plot_var_list,
                         Field3DWorkspace& scratch,
                         amrex::MultiFab& mf_plot_target,
                         int dst_comp_count,
                         amrex::Real tnew);

    void PreparePlot3DWorkspace (const amrex::Vector<std::string>& plot_var_list,
                             Field3DWorkspace& scratch,
                             int max_lev = -1,
                             bool sync_sol_flag = true);

    void setup_station_sampler ();
    void locate_station_pts ();
    void locate_station_stencils ();
    void sample_station_set (amrex::Real time);
    void write_station_buffers () const;
    const amrex::MultiFab& station_floor_mf (int lev);

    void configure_obs_nudging ();

    void atmsim_enforce_hse (int lev,
                          amrex::MultiFab& dens, amrex::MultiFab& pres, amrex::MultiFab& pi,
                          amrex::MultiFab& th, amrex::MultiFab& qv,
                          std::unique_ptr<amrex::MultiFab>& z_cc_field);

    void load_state_from_sounding (int lev);

    void fill_reference_from_sounding (int lev, amrex::MultiFab& reference_state_mf);

    void fill_reference_from_sounding_on (int lev, amrex::MultiFab& grid_ref_mf,
                                                  const amrex::MultiFab& z_node_g_mf,
                                                  const amrex::MultiFab* z_cc_grown_mf);

    bool has_nest_base_state (int lev);

    void build_nested_reference_state (int lev, amrex::MultiFab& bs);

    void uniform_height_nodes (int lev, amrex::MultiFab& z_node_heights);

    void refresh_ref_state_sounding (int lev, amrex::MultiFab& reference_state_mf);

    void refresh_ref_state (int lev);

    void refresh_ref_state_coarse (int lev);

    void extend_hydrostatic_profile_vertical (int lev, amrex::MultiFab& bs);

    void make_base_state_padded (int lev, const amrex::MultiFab& bs, int grow,
                                         const amrex::IntVect& ng, amrex::MultiFab& grid_ref_mf,
                                         std::unique_ptr<amrex::MultiFab>& z_node_g_mf,
                                         std::unique_ptr<amrex::MultiFab>& z_cc_grown_mf);

    void transfer_base_state_from_grown (int lev, amrex::MultiFab& bs, const amrex::MultiFab& grid_ref_mf);

    void assert_hse_base_state (int lev, const std::string& when, bool fatal_on_hse_fail = true);

    const InputProfileData& snd_profile_lev (int lev);

    const LsForceData& lsforce_at_level (int lev);

    void setup_embedded_forcing (int lev);

    void init_ibebal ();
    void ibebal_rebuild_after_regrid (const std::vector<ImmersedFaceSet::RegridSnapshot>& old_state);
    void ibebal_request_two_stream_canopy ();
    void ibebal_check_refined_levels () const;
    void ibebal_check_sun_matches_two_stream () const;
    void ibebal_check_two_stream_provider () const;
    void ibebal_check_two_stream_buildings () const;
    void ibebal_give_ground_walls (int lev);
    void ibebal_give_roofs (int lev);
    [[nodiscard]] bool ibebal_two_stream_buildings () const {
        return ibebal_params.enable && ibebal_params.bldg_sweep && solveConfig.radiation_type == RadiationKind::BiStream;
    }
    [[nodiscard]] bool ibebal_after_radiation () const {
        return ibebal_params.enable && ibebal_params.radiativetransfer == "two_stream";
    }
    void ibebal_set_two_stream_sun (int lev, amrex::Real time);
    void ibebal_write_checkpoint (const std::string& checkpointname, int lev) const;
    void ibebal_report (int nstep, amrex::Real time);
    amrex::Real ibebal_bulk_richardson_height (int lev, const amrex::MultiFab& cons,
                                              const amrex::MultiFab& xvel, const amrex::MultiFab& yvel);
    void ibebal_advance (int lev, amrex::Real time, amrex::Real dt_lev, const amrex::MultiFab& cons,
                        const amrex::MultiFab& xvel, const amrex::MultiFab& yvel, const amrex::MultiFab& zvel);

    void sponge_file (int lev);

    void fill_state_from_hydrostatic (int lev);

    void setup_thin_body_level (int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);

    void LoadForecastStateFields (const int lev,
                                     const std::string& filename,
                                     const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                     amrex::Vector<amrex::Vector<amrex::MultiFab>>& forecast_buffer);

    void LoadFromRawBinary (const int lev,
                                   const std::string& filename,
                                   const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                                   amrex::MultiFab& cons,
                                   amrex::MultiFab& xvel,
                                   amrex::MultiFab& yvel,
                                   amrex::MultiFab& zvel,
                                   amrex::MultiFab& geo_position);

    void LoadSurfaceStateFields (const int lev,
                                    const std::string& filename,
                                    amrex::Vector<amrex::MultiFab>& sfc_state_vec);


    void InterpForcingFields (const int nlevs,
                                   const double time,
                                   amrex::Vector<std::unique_ptr<amrex::MultiFab>>& z_phys_nd,
                                   bool regrid_force_reload);

    void InterpolateSurfaceForcing (const int nlevs,
                                   const double time,
                                   amrex::Vector<std::unique_ptr<amrex::MultiFab>>& z_phys_nd,
                                   bool regrid_force_reload);

    void load_raw_surface_fields (int lev, bool require_mask_match);

    void build_ensemble_base_state (int lev,
                                               amrex::MultiFab& mf_cc_perturbation,
                                               amrex::MultiFab& conserved_offset,
                                               amrex::MultiFab& xvel_pert_mf,
                                               amrex::MultiFab& yvel_pert_mf,
                                               amrex::MultiFab& zvel_pert_mf);

    void sample_noise_perturbations (const int lev,
                                      amrex::MultiFab& mf_cc_perturbation);

    void smooth_perturbation_field (const int lev,
                                                    amrex::MultiFab& mf_cc_perturbation);

    void SaveEnsemblePerturbations (const int assim_iteration);

    void ExecuteDataAssimilation (int assim_iteration);

    void EnsembleCalibrationCheck_Idealized ();

    void SetEnsembleOutputDirs (const int assim_iteration, const int member_index);

    void SetEnsembleRestartName (int assim_iteration, int member_index);

    void apply_custom_initial_state (int lev);
    void make_low_mach_initial_state (int lev);


    std::string input_namespace {"sim"};

    std::set<std::string> user_input_keys;

    void populate_from_boundary_planes (int lev,
                              const amrex::Vector<amrex::MultiFab*>& mfs,
                              double time,
                              bool state_only = false);



    void load_binary_initial_state (int lev, double time_from_origin);

    void setup_wind_turbines (int lev);
    void place_windfarm_markers (int lev);
    void step_windfarm_model (const amrex::Geometry& a_geom,
                           const double& advance_timestep,
                           amrex::MultiFab& state_working,
                           amrex::MultiFab& x_vel_old,
                           amrex::MultiFab& y_vel_old,
                           amrex::MultiFab& vert_vel_old,
                           amrex::MultiFab& mf_windfarm_vars,
                           const amrex::MultiFab& mf_turbine_count,
                           const amrex::MultiFab& mf_sample_mask,
                           const amrex::MultiFab* z_phys_nd,
                           const amrex::MultiFab* z_phys_center,
                           const double& time);

    void MakeEmbeddedBoundary ();
    void make_eb_cuboid ();
    void make_plain_geometry ();

    void AverageDownTo (int crse_lev,
                        int scomp,
                        int ncomp,
                        bool include_momenta_in_average = true);

    void CoarsenMoistState (int crse_lev);

    void push_detJ_to_coarse (int crse_lev);
    bool uses_volume_weighted_avg (int crse_lev) const;

    void CoarsenPerturbedCons (int crse_lev, int scomp, int ncomp);

    void WriteCheckpointFile () const;

    void ReadCheckpointFile ();

    void LoadVelocityOnlyRestart (int target_fill_index, std::string& chkfile);

    void LoadSurfaceLayerRestart ();

    void migrate_old_precip_totals (int lev);

    void migrate_old_surface_temp (
        int lev,
        const atmsim_checkpoint_surface_temperature::GroundTempRemapPlan& plan,
        amrex::Vector<int>& recovered_sfc_pres);

    void turb_pert_auto_refresh (int lev, double time);
    void turb_pert_fit_height_range (int lev);

    void fill_terrain_height_grid  (int lev, amrex::MultiFab& z_phys_mf, double time_from_origin);
    void assemble_node_heights        (int lev, const amrex::MultiFab* coarse_node_heights, amrex::MultiFab& dst, double time);
    void build_physical_heights            (int lev, double time_from_origin,
                                bool with_immersed_shape = true);
    void rebuild_zphys          (int lev, amrex::Real time, std::unique_ptr<amrex::MultiFab>& zphys_nd_scratch);
    void refresh_terrain_fabs (int lev);
    bool metrics_inherited   (int lev);
    void make_metrics_inherited (int lev);
    void refresh_zsfc_node        (int lev);
    void make_terrain_masking (int lev);
    void snapshot_underlying_mask (int lev);
    void sync_immersed_mask (int lev);
    void reindex_fitted_bldg_fill ();
    void build_immersed_obstacle_heights (int lev);
    void build_fitted_obstacle_eb (int lev);

    [[nodiscard]] bool embedded_forcing_enabled (int lev) const noexcept
    {
        return solveConfig.terrain_mode == TerrainKind::BodyForcing ||
               solveConfig.bldg_forcing_enabled(lev, geom[lev]);
    }

    [[nodiscard]] bool obstacle_forcing_active (int lev) const noexcept
    {
        return solveConfig.bldg_forcing_enabled(lev, geom[lev]);
    }

    bool m_driver_has_air_to_sea_coupling = false;
    bool m_driver_bidirectional_link = false;
    bool m_driver_air_to_sea_state_mode = true;

    bool m_driver_provides_waves = false;

    std::unique_ptr<amrex::MultiFab>  m_ocean_surface_temp;
    std::unique_ptr<amrex::iMultiFab> m_ocean_surface_temp_valid;

    std::unique_ptr<amrex::MultiFab> m_grid_rotation_cos;
    std::unique_ptr<amrex::MultiFab> m_grid_rotation_sin;
    bool m_warned_grid_no_geo = false;
    void SetCouplerRotationFields ();
    std::unique_ptr<amrex::MultiFab>  m_ocean_current_east;
    std::unique_ptr<amrex::MultiFab>  m_ocean_current_north;
    std::unique_ptr<amrex::iMultiFab> m_ocean_current_valid;

    struct OceanCouplingFields {
        std::unique_ptr<amrex::MultiFab>  sst;
        std::unique_ptr<amrex::iMultiFab> sst_ok_mask;
        std::unique_ptr<amrex::MultiFab>  ocean_current_east;
        std::unique_ptr<amrex::MultiFab>  ocean_current_north;
        std::unique_ptr<amrex::iMultiFab> ocean_current_mask;
        std::unique_ptr<amrex::MultiFab>  grid_angle_cos;
        std::unique_ptr<amrex::MultiFab>  rot_sin_mf;
    };
    amrex::Vector<OceanCouplingFields> m_ocean_fields_by_level;
    OceanCouplingFields& OceanCouplingFieldsAt (int lev);
    void PropagateCurrentsToFiner (int lev_min = 1);
    void PropagateSeaSurfaceTempToFiner (int lev_min = 1);

    bool m_warned_ocean_sst_refused = false;
    bool m_warned_ocean_current_refused = false;
    bool m_ocean_surface_temp_screened = false;
    amrex::Real m_warned_ocean_sst_lo = amrex::Real(260.0);
    amrex::Real m_warned_ocean_sst_hi = amrex::Real(320.0);
    amrex::Long m_warned_ocean_sst_nan_count = 0;

    std::unique_ptr<amrex::MultiFab> m_air_to_sea_precip_accum;
    std::unique_ptr<amrex::MultiFab> m_air_to_sea_precip_rate;
    amrex::Real m_air_to_sea_precip_time = amrex::Real(0.0);
    [[nodiscard]] bool HasOceanPrecipInput () const;
    void SampleCouplingPrecip (amrex::MultiFab& surf_precip_accum) const;

private:


    void ReadParameters ();
    void ValidateParameters ();

    [[nodiscard]] bool surface_layer_inputs_given (const std::string& prefix) const;

    [[nodiscard]] bool eb_sfc_layer_on () const;

    [[nodiscard]] int theta_inflow_face_index (const amrex::Orientation& ori) const;

    void apply_custom_forcing (int lev, amrex::Real time);

    void AverageDown ();

    void refresh_diffusive_fabs (int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);

    void make_reflux_buffer (int lev);

    void make_sbm_reflux_buffer (int lev);
    void attach_sbm_flux_registers (int lev);
    void populate_sbm_level_from_coarse (int lev, amrex::Real time,
                                     const amrex::BoxArray& ba,
                                     const amrex::DistributionMapping& dm);
    void rebuild_sbm_level (int lev, amrex::Real time,
                           const amrex::BoxArray& ba,
                           const amrex::DistributionMapping& dm);
    void sbm_sync_levels (int nstep);
    void setup_sbm_domain_bcs ();
    void populate_sbm_mixing_density (int lev, amrex::MultiFab& density);

    void Construct_AtmSimFillPatchers (int lev);

    void Define_AtmSimFillPatchers (int lev);

    void allocateProfileArrays ();

    void setup_domain_boundaries ();
    void setup_physical_boundaries (bool& prim_theta_flag);

    void load_initial_edge_planes (amrex::Real time);

    void make_cut_cell_factories (int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm);

    void allocate_level_state (int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                     amrex::Vector<amrex::MultiFab>& state_vec_new, amrex::Vector<amrex::MultiFab>& state_vec_old,
                     amrex::MultiFab& init_base_out,
                     std::unique_ptr<amrex::MultiFab>& scratch_zphys_nd);

    void turb_pert_refresh (const int lev, const double dt);
    void turb_pert_uniform_wind_refresh (int lev, double time);
    void turb_pert_strength (const int lev);
    void turb_pert_strength_w (const int lev);

    void initialize_integrator (int lev, amrex::MultiFab& init_state_mf, amrex::MultiFab& vel_stack_mf);

    void make_boundary_functors (int lev);

    void setup_land_model_at_level (int lev, bool regrid_triggered = false,
                            int src_level_idx = -1, bool from_raw_input = false,
                            bool run_lsm_setup_now = false);

    void setupMicrophysics (const int&);

    void setupFireModel (const int&);

    void setupFloodModel (const int&);

    void setupWindFarmModels (const int&);

    void initializeEB ();

    [[nodiscard]] bool is_fitted_building_eb_postponed () const noexcept {
        std::string geometry = "terrain";
        amrex::ParmParse eb2_pp("eb2");
        eb2_pp.query("geometry", geometry);
        return solveConfig.terrain_mode == TerrainKind::StaticConforming &&
               solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing &&
               geometry == "terrain";
    }

    void PopulateCoarseLevelPatch (int lev, double time,
                             const amrex::Vector<amrex::MultiFab*>& mfs_velocity,
                             bool state_only=false);

    void PopulateFineLevelPatch (int lev, double time,
                             const amrex::Vector<amrex::MultiFab*>& mfs_velocity,
                             const amrex::Vector<amrex::MultiFab*>& mfs_momentum,
                             bool fill_set_enabled=true, bool state_only=false,
                             bool perturb_interp_ok=true, bool jac_weighted_flag=false);

    bool jac_weighted_interp () const;

    void PopulateTwoLevelCons (int lev, amrex::MultiFab& mf, const amrex::IntVect& nghost,
                                 amrex::Real time,
                                 const amrex::Vector<amrex::MultiFab*>& cmf,
                                 const amrex::Vector<amrex::Real>& ctime,
                                 const amrex::Vector<amrex::MultiFab*>& fmf,
                                 const amrex::Vector<amrex::Real>& ftime,
                                 int scomp, int dcomp, int ncomp, int bccomp,
                                 bool disturbance_form = true, bool jac_weighted_flag = false);

    void RefineConsFromParent (int lev, amrex::MultiFab& mf, const amrex::IntVect& nghost,
                                    const amrex::MultiFab& cmf, bool jac_weighted_flag = false);


    void PopulateIntermediatePatch (int lev, double time,
                                const amrex::Vector<amrex::MultiFab*>& mfs_velocity,
                                const amrex::Vector<amrex::MultiFab*>& mfs_momentum,
                                int cons_grow_width, int vel_grow_width, bool state_only, int cons_comp_start, int state_ncomp);

    void FillCoarsePatch (int lev, double time);

    void timeStep (int lev, double time, int iteration);

    void Advance (int lev, double time, double dt_lev, int iteration, int ncycle);

    void setupHydrostaticState ();
    void setupHydrostaticState (int lev);

    void resample_base_state_from_coarse (int lev);

    void setupRayleigh_at_level (const int& lev);

    void setupSpongeLayer ();

    void setupSpongeLayer_at_level (int lev);

    void setRayleighRefSoundingLev (int lev);

    void setSpongeRefSounding (bool restarting);

    void setSpongeRefLev (int lev);

    void ComputeDt (int step = -1, double elapsed_sim_time = 0.0);

    [[nodiscard]] std::string PlotFileName (int lev) const;

    static amrex::Vector<std::string> PlotFileVarNames (amrex::Vector<std::string> plot_var_list);

    void setPlotVariables (const std::string& plot_var_str, amrex::Vector<std::string>& plot_var_list);
    void normalizePlot3DNames (amrex::Vector<std::string>& plot_var_list);
    void addPlot3DVariables (const amrex::Vector<std::string>& plot_var_list,
                                amrex::Vector<std::string>& a_plot_var_list);
    void setSlabVariables (const std::string& plot_var_str, amrex::Vector<std::string>& plot_var_list);
    void addPlotVariables (const std::string& plot_var_str, amrex::Vector<std::string>& plot_var_list);

    void setSubboxVariables (const std::string& subbox_var_str, amrex::Vector<std::string>& subbox_var_list);


    amrex::Vector<std::unique_ptr<amrex::MultiFab>> north_mf, lon_fields;

    MesoSurfaceFields meso_surface_fields;

    [[nodiscard]] bool reads_meso_surface_fields () const {
        return (solveConfig.land_model_type == LandModelScheme::None) &&
               (solveConfig.radiation_type == RadiationKind::BiStream) &&
               solveConfig.radiationSettings.ebal_prognostic_enable;
    }

    [[nodiscard]] bool reads_meso_building_heights (int lev) const {
        amrex::ParmParse pp("sim");
        std::string bldg_text_file;
        const bool buildings_file_given = pp.query("buildings_file_name", bldg_text_file);
        return !buildings_file_given && is_fitted_building_eb_postponed() &&
               solveConfig.obstacle_forcing_gridded(geom[lev]);
    }

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> sinLatMap_m, latCosine_m;

    InputProfileData sounding_profile_data;

    amrex::Vector<std::unique_ptr<InputProfileData>> sounding_profile_data_fine;

    InputRelaxData sponge_profile_data;

    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> xvel_bc_buf;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> yvel_bc_buf;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> zvel_bc_buf;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> th_bc_list;

    amrex::Array<InflowTable, 2*AMREX_SPACEDIM> m_inlet_profiles;

    amrex::Vector<amrex::TableData<amrex::Real, 1>> density_plane_avg;
    amrex::Vector<amrex::TableData<amrex::Real, 1>> temp_horiz_mean;

    bool read_dirichlet_data_file (const std::string input_file);

    void configure_inflow_profile (const std::string& bc_name, amrex::Orientation ori,
                              const std::string& kind, amrex::ParmParse& pp);

    void LoadStartupFile ();

    void SeedLevelState (int lev, const amrex::MultiFab& start_state_data);

    static void GotoNextLine (std::istream& is);

    void post_update (amrex::MultiFab& state_store_mf, double time, const amrex::Geometry& geom);
    void fill_rhs (amrex::MultiFab& rhs_state_mf, const amrex::MultiFab& state_store_mf, double time, const amrex::Geometry& geom);


    std::unique_ptr<ProblemSetup> prob = nullptr;

    amrex::Vector<int> boxes_per_level;
    amrex::Vector<int> files_per_level;
    amrex::Vector<amrex::Vector<amrex::Box>> saved_boxes_by_level;

    amrex::Vector<int> istep;
    int m_loaded_ckpt_step = -1;
    amrex::Vector<double> level_birth_time;
    amrex::Vector<int> nsubsteps;

    amrex::Vector<int> rad_interp_pending;

    amrex::Vector<double> t_new;
    amrex::Vector<double> t_old;
    amrex::Vector<double> dt;
    amrex::Vector<long> mri_substep_ratio;

    amrex::Vector<amrex::Vector<amrex::MultiFab> > vars_next;
    amrex::Vector<amrex::Vector<amrex::MultiFab> > vars_prev;

    amrex::Vector<amrex::Vector<amrex::MultiFab> > pressure_grad;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> vel_time_mean;
    amrex::Vector<double> t_avg_count;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> interval_averages;
    amrex::Vector<double> t_mean_count;
    int interval_reset_applied{0};
    amrex::Vector<std::unique_ptr<MultirateSplitIntegrator<amrex::Vector<amrex::MultiFab> > > > multirate_integrators;

    amrex::Vector<amrex::MultiFab> pp_incr;

    amrex::Vector<amrex::Array<std::unique_ptr<amrex::MultiFab>,AMREX_SPACEDIM>> exner_upw_dir;
    amrex::Vector<amrex::Array<std::unique_ptr<amrex::MultiFab>,AMREX_SPACEDIM>> exner_upw_dir_stage;

    void setup_upwind_direction (int lev);

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> exner_adv_rt;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> exner_src;

    amrex::Vector<amrex::MultiFab> lagged_rt_increment;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> microphys_heating;
    amrex::Vector<amrex::MultiFab> mean_xmom;
    amrex::Vector<amrex::MultiFab> mean_ymom;
    amrex::Vector<amrex::MultiFab> mean_zmom;

    amrex::Vector<std::unique_ptr<AtmSimBoundaryFiller_cons>> bcfuncs_cons;
    amrex::Vector<std::unique_ptr<AtmSimBoundaryFiller_u>> bcfuncs_u;
    amrex::Vector<std::unique_ptr<AtmSimBoundaryFiller_v>> bcfuncs_v;
    amrex::Vector<std::unique_ptr<AtmSimBoundaryFiller_w>> bcfuncs_w;
    amrex::Vector<std::unique_ptr<AtmSimBoundaryFiller_base>> bcfuncs_base;
    amrex::Vector<std::unique_ptr<AtmSimBoundaryFiller_base>> bcfuncs_base_new;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> pot_temp_prim;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> vapor_mix_prim;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> rain_mix_prim;

    amrex::Vector<amrex::MultiFab> mom_x_old;
    amrex::Vector<amrex::MultiFab> mom_x_new;
    amrex::Vector<amrex::MultiFab> mom_y_old;
    amrex::Vector<amrex::MultiFab> mom_y_new;
    amrex::Vector<amrex::MultiFab> mom_z_old;
    amrex::Vector<amrex::MultiFab> mom_z_new;

    amrex::Vector<amrex::MultiFab> zmom_crse_mf;

    std::unique_ptr<Microphysics> micro;
    std::unique_ptr<atmsim_sbm::SBMLevelStore> sbm_state_mgr;
    amrex::Vector<std::unique_ptr<atmsim_sbm::SBMAMRSeamLedger>> sbm_level_fluxregs;
    std::vector<amrex::Real> sbm_qual_init_inventory;
    std::vector<amrex::Real> sbm_budget_inv_ref;
    std::vector<double> sbm_budget_out_ref;
    std::vector<double> sbm_budget_gross_ref;
    std::uint64_t sbm_budget_term_ref{0};
    std::unique_ptr<atmsim_sbm::SBMSpectralDriver> sbm_transport_obj;
    std::unique_ptr<atmsim_ancillary::AncillaryInertTracer> passive_tracer_model;
    std::unique_ptr<ScalarBudgetLedger> chamber_budget_tracker;
    atmsim_cloud_chamber::Config chamber_setup;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> moist_mf_list;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> surface_precip_mf;


    std::unique_ptr<TurbineArray> wind_farm_obj;
    amrex::Vector<amrex::MultiFab> WindTurbineField;
    amrex::Vector<amrex::MultiFab> windfarm_vars;

    amrex::Vector<amrex::MultiFab> CellMarkers;

    std::unique_ptr<SurfaceCoupler> m_SfcBoundaryModel = nullptr;

    LandModelHost lsm;
    CityCanopy urban_module;
    amrex::Vector<std::string> landsurf_data_name;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> land_store;
    amrex::Vector<std::string> landsurf_flux_name;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> land_flux;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> urban_store;
    amrex::Vector<std::string> urban_name_list;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> urban_flux_store;

    LsForceData lsf;

    amrex::Vector<std::unique_ptr<LsForceData>> lsforce_fine;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> nudging_ref_fields;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> lsforce_data;

    amrex::Vector<std::unique_ptr<IRadModel>> rad;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> heat_rate_mf;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> rad_flux_mf;

    amrex::Real solar_decl_val = 0.0;
    amrex::Real frac_day = 0.0;

    DualFluxRadiation twostream_solver;
    LandEbalModel land_relaxation_model;
    RelaxRadForcing rrtmgp_lsm_obj;
    OrographicShade terrain_shade_obj;

    amrex::Vector<std::unique_ptr<ClosureDriver>> shoc_level_drivers;
    amrex::Vector<std::unique_ptr<twohalf_edmf::PblStateStore>> edmf_level_states;

    bool plot_radiation = false;
    int rad_datalog_int = -1;

    int iface_fill_width{0};
    int iface_fill_set_width{0};

    bool disturbance_interp{true};

    bool disturbance_avgdown{false};
    amrex::Vector<AtmSimGhostFiller> CellPatchers;
    amrex::Vector<AtmSimGhostFiller> XFacePatchers;
    amrex::Vector<AtmSimGhostFiller> YFacePatchers;
    amrex::Vector<AtmSimGhostFiller> ZFacePatchers;

    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> Tau;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> Stress_adjust;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> turbDiffusivity_lev;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> strain_sq_lev;

    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>  sst_by_lev;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>  tsk_by_lev;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::iMultiFab>>> land_flag_lev;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> base_lmask_lev;

    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::iMultiFab>>> vegetation_class_lev;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::iMultiFab>>> soil_class_lev;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>  urban_share_lev;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> subfilter_hfx1_lev, subfilter_hfx2_lev, subfilter_hfx3_lev;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> subfilter_diss_lev;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> subfilter_q1fx1_lev, subfilter_q1fx2_lev, subfilter_q1fx3_lev;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> subfilter_q2fx3_lev;

    amrex::Vector<amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>> embedded_stress;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> heat_flux_zface_eb;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> vap_flux3_eb;

    amrex::Vector<amrex::Vector<amrex::Real>> level_heights_stag;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> z_phys_nd;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> z_phys_center;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> z_surface_node;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   jacobian_cc;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   ax;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   ay;

    struct CoarseFineZFaceBoxes {
        amrex::BoxArray fba;
        amrex::DistributionMapping fdm;
        std::map<int, amrex::Vector<amrex::Box>> patches;
        amrex::Vector<int> strip_box_idx;
        amrex::DistributionMapping sdm;
        amrex::BoxArray ba_patch, ba_patch_x, ba_patch_y, ba_patch_z, ba_patch_xyz;
        amrex::BoxArray ba_plane_x, ba_plane_y;
        amrex::BoxArray ba_cfz, ba_cfx, ba_cfy;
        amrex::BoxArray ba_f, ba_xface, ba_yface;
    };
    const CoarseFineZFaceBoxes& iface_zface_layout (int lev);
    std::map<int, CoarseFineZFaceBoxes> m_coarse_fine_zface_cache;

    amrex::Vector<CoarseFineFluxArchive> m_coarse_fine_flux_log;

    static bool seam_flux_history_enabled ();
    bool iface_flux_log_on (int crse_lev) const;
    bool iface_momentum_enabled (int lev) const;
public:
    std::array<const amrex::MultiFab*,2> iface_side_arrays (int lev, const amrex::MultiFab& cons);
private:
    void iface_momentum_log (int crse_lev, int acoustic_step_index, int n_inner_steps,
                                  double t_begin_val, double t_finish,
                                  const amrex::MultiFab& q_cell_prev, const amrex::MultiFab& q_cell_next,
                                  bool substeps);
    void iface_flux_log_add (int crse_lev, int acoustic_step_index, int n_inner_steps,
                                 amrex::Real t_begin_val, amrex::Real t_finish,
                                 const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& rec,
                                 const amrex::MultiFab& rho_w_before, const amrex::MultiFab& rho_w_after);
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   az;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> z_node_src_mf;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> z_cc_src_mf;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   jacobian_cc_src;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   xarea_src;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   yarea_src;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   zarea_src;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> z_node_new_mf;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>>   jacobian_cc_new;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> z_t_rk_mf;

    IbEbalParams ibebal_params;
    amrex::Vector<std::unique_ptr<ImmersedFaceSet>> m_ibebal;
    DualFluxRadiation::OrbitParamCache ibebal_orbit;
    amrex::Real ibebal_z_i_level0 = 0.0;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> blank_mf_list;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> blank_xface_list;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> blank_yface_list;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> blank_zface_list;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> immersed_wall_xzface;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> immersed_wall_yzface;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> immersed_wall_zface;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> immersed_wall_heat_flux;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> immersed_wall_moisture_flux;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> immersed_wall_tke_target;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> immersed_wall_height;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>>  wall_dist_mf;

    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> mapfac;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> fine_mask;

    amrex::Vector<amrex::Vector<amrex::Real>> stretch_dz_host;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real>> stretch_dz_dev;

    amrex::Vector<amrex::MultiFab> background_state;
    amrex::Vector<amrex::MultiFab> reference_state_new;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> sig_wave_height;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> WaveLength;

    amrex::Vector<std::unique_ptr<amrex::YAFluxRegister>> advective_flux_register;

    amrex::Vector           <amrex::BCRec> domain_bc_records;
    amrex::Gpu::DeviceVector<amrex::BCRec> domain_bc_records_d;

    amrex::Array<std::string,2*AMREX_SPACEDIM> side_bc_kind;

    amrex::Array<amrex::Array<amrex::Real, AMREX_SPACEDIM*2>, AMREX_SPACEDIM+NBOUNDARY_max> m_bc_fixed_vals;

    amrex::Array<amrex::Array<amrex::Real, AMREX_SPACEDIM*2>, AMREX_SPACEDIM+NBOUNDARY_max> m_bc_gradient_vals;

    amrex::Array<amrex::Array<atmsim_boundary_scalar::ScalarCondIntent, AMREX_SPACEDIM*2>, NBOUNDARY_max>
        m_scalar_wall_policy{};

    amrex::Array<bool, AMREX_SPACEDIM*2> m_bc_transparent = {{false}};
    amrex::Array<int, AMREX_SPACEDIM*2> m_theta_from_file = {{0}};
    amrex::Array<bool, AMREX_SPACEDIM*2> m_fixed_file_face = {{false}};
    amrex::Array<amrex::Array<int, AMREX_SPACEDIM*2>, NBOUNDARY_max> m_bc_input_flags{};

    amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2> physical_bc_kind;

    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> xflux_mask_mf;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> yflux_mask_mf;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> zflux_mask_mf;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> shell_xforce_mf;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> shell_yforce_mf;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> shell_zforce_mf;

    static int recent_plot3d_step_1;
    static int recent_plot3d_step_2;
    static int recent_plot2d_step_1;
    static int recent_plot2d_step_2;
    static int recent_chkpt_step;

    static double recent_plot3d_time_1;
    static double recent_plot3d_time_2;
    static double recent_plot2d_time_1;
    static double recent_plot2d_time_2;
    static double recent_chkpt_time;


    amrex::Vector<int> recent_subvol_step;
    amrex::Vector<double> recent_subvol_time;

    static bool snap_file_on_restart;

    const int data_field_width = 14;
    const int data_field_precision = 6;
    const int time_fmt_digits = 13;


    int max_step = -1;

    static double start_time;
    static double  stop_time;

    bool datetime_on = false;
    const std::string timestamp_pattern = "%Y-%m-%d %H:%M:%S";

    std::string restart_chkfile = "";

    atmsim_provenance::RunProvenance run_lineage;

    static amrex::Real cfl;
    static amrex::Real sub_cfl_frac;
    static amrex::Real first_step_dt_scale;
    static amrex::Real change_max;
    static double initial_max_timestep;
    static double dt_max;

    static bool viscous_dt_check;
    static bool viscous_dt_limit;
    static amrex::Real viscous_cfl;
    bool viscous_first_call = true;
    amrex::Vector<amrex::Real> viscous_fourier_warned;
    amrex::Vector<amrex::BoxArray> slope_rpt_grids;
    amrex::Vector<amrex::BoxArray> sloped_face_grids;
    amrex::Vector<amrex::Array<bool,4>> sloped_face_warned;
    amrex::Vector<amrex::BoxArray> pinned_dt_check_grids;
    amrex::Vector<int> pinned_dt_cfl_warned;
    amrex::Vector<amrex::BoxArray> slope_grid_snapshot;
    amrex::Vector<amrex::Real> slope_rpt_scale;

    amrex::Vector<double> pinned_dt;
    amrex::Vector<double> pinned_fast_dt;
    amrex::Vector<double> pinned_dt_input;
    amrex::Vector<double> pinned_fast_dt_input;
    static int pinned_mri_dt_ratio;
    static bool pinned_dt_cfl_limit;

    int regrid_int = -1;

    bool regrid_level_0_on_restart = false;

    amrex::Vector<amrex::BoxArray>            ba_restart;
    amrex::Vector<amrex::DistributionMapping> checkpoint_distmap;
    bool lev0_regrid_on_restart = false;

    void load_chkpt_field (amrex::MultiFab& dst,
                             const std::string& mf_name,
                             int lev,
                             int scomp, int dcomp, int ncomp,
                             const amrex::IntVect& target_ghosts,
                             bool src_ghost_flag = false);

    bool load_chkpt_field_opt (amrex::MultiFab& dst,
                                        const std::string& mf_name,
                                        int lev,
                                        int scomp, int dcomp, int ncomp,
                                        const amrex::IntVect& target_ghosts,
                                        bool src_ghost_flag = false);

    std::string snap3d_prefix_1 {"plt_1_"};
    std::string snap3d_prefix_2 {"plt_2_"};
    std::string snap2d_prefix_1 {"plt2d_1_"};
    std::string snap2d_prefix_2 {"plt2d_2_"};
    std::string subbox_file_stem {"subvol"};
    int m_volume_plot_stride_1 = -1;
    int m_volume_plot_stride_2 = -1;
    int m_planar_plot_stride_1 = -1;
    int m_planar_plot_stride_2 = -1;

    amrex::Vector<int> m_subvol_int;
    amrex::Vector<double> m_subvol_cadence;

    double m_volume_plot_period_1 = -1.0;
    double m_volume_plot_period_2 = -1.0;
    double m_planar_plot_period_1 = -1.0;
    double m_planar_plot_period_2 = -1.0;
    bool m_face_plot_velocity = false;
    bool m_face_plot_deviation = false;
    bool m_face_plot_terrain_mask = false;

    bool plot_land = false;
    bool plot_surf_model = false;

    int profile_int = -1;
    bool use_cell_center_profiles = true;

    std::string check_file {"chk"};
    int m_check_int = -1;
    double m_checkpoint_period = -1.0;

    amrex::Vector<std::string> subbox3d_var_list;

    amrex::Vector<std::string> snap3d_var_names_1;
    amrex::Vector<std::string> snap3d_var_names_2;
    amrex::Vector<std::string> snap2d_var_names_1;
    amrex::Vector<std::string> snap2d_var_names_2;
    plotfile_slab::CloudOpticsSettings optics_coefficients;
    bool optics_coefficients_logged = false;
    plotfile_slab::CloudyPBLSettings pbl_cloud_settings;
    bool pbl_cloud_settings_logged = false;
    const amrex::Vector<std::string> state_var_names = atmsim_plotfile::snap3d_conserved_labels();

    const amrex::Vector<std::string> computed_field_names {"temp", "pottemp", "KE", "scalar", "soundspeed", "pert_t",
                                                    "reflectivity","max_reflectivity", "precipitable", "unstable_cape",
                                                    "vorticity_x","vorticity_y","vorticity_z",
                                                    "helicity", "local_helicity", "vort_stretching",
                                                    "lateral_convergence",
                                                    "magvel", "divU",
                                                    "pres_hse", "dens_hse", "theta_hse", "exner_base", "vap_hse_base",
                                                    "pressure", "pert_pres", "pert_dens",
                                                    "buoy_force", "equiv_theta", "VPD",
                                                    "turb_total", "SMark0", "SMark1",
                                                    "dpdx", "dpdy", "dpdz", "pres_hse_x", "pres_hse_y",
                                                    "z_phys_mf", "detJ", "h_xi", "h_eta", "h_zeta",
                                                    "mapfac", "north_mf", "lon_fields",
                                                    "u_t_avg", "v_t_avg", "w_t_avg", "umag_t_avg",
                                                    "u_mean", "v_mean_fab", "w_avg", "pot_temp_mean",
                                                    "uu_mean", "vv_mean", "ww_mean", "uw_mean", "vw_mean", "wtheta_mean",
                                                    "uu_prime", "vv_prime", "ww_prime", "uw_fluct", "vw_fluct", "wtheta_fluct", "tke_resolved",
                                                    "nut",
                                                    "Kmv","Kmh",
                                                    "Khv","Khh",
                                                    "Lturb",
                                                    "Rt", "cmu", "cmu_stability_ratio",
                                                    "visc_cap_ratio",
                                                    "lt_N2", "lt_shear",
                                                    "bl_height", "shoc_cloud_frac", "shoc_condensate", "shoc_condensate_var", "shoc_condensation",
                                                    "w_condensate_moment", "w_virt_pot_temp_moment", "w_moment",
                                                    "liq_pot_temp_moment", "qtot_moment", "qtot_liq_pot_temp_moment", "w_liq_pot_temp_moment", "w_qtot_moment", "w3",
                                                    "stability_freq", "isotropy_ratio", "shear_production", "buoyancy_production", "tkin_dissipation",
                                                    "mynn_cldfrac", "mynn_qc_bl", "mynn_qi_bl",
                                                    "mynn_edmf_a", "mynn_edmf_w", "mynn_edmf_qt", "mynn_edmf_thl", "mynn_edmf_qc",
                                                    "mynn_uw", "mynn_vw", "mynn_wthl", "mynn_wqv",
                                                    "mynn_ztop", "mynn_maxmf",
                                                    "wall_dist_mf",
                                                    "tke_sink",
                                                    "air_density", "qv", "qc", "qi", "qrain", "snowfall_rate", "qgraup",
                                                    "qt", "qn", "qp", "saturation_mix", "nc", "ni", "nr", "ns", "ng", "nn",
                                                    "rain_precip_sum", "snow_precip_sum", "graupel_precip_sum", "total_precip_sum",
                                                    "rel_humidity", "condensation_rate",
                                                    "terrain_IB_mask",
                                                    "ibebal_nfaces", "ibebal_tskin",
                                                    "ibseb_sw_abs", "ibseb_shadow",
                                                    "ibseb_lw_net", "ibseb_f_sky", "ibebal_H", "ibseb_G",
                                                    "volfrac"
                                                    ,"qsrc_sw", "qsrc_lw",
                                                    "Tau11", "Tau12", "StressXZ", "Tau21", "Tau22", "StressYZ", "Tau31", "Tau32", "Tau33",
                                                    "sfs_heat_flux1", "sfs_heat_flux2", "heat_flux_zface", "sfs_scalar1_flux1", "sfs_scalar1_flux2", "sfs_scalar1_flux3", "sfs_scalar2_flux3"
                                                   };

    const amrex::Vector<std::string> computed_subvol_field_names {"soundspeed", "temp", "pottemp", "KE", "scalar",
                                                           "precipitable", "unstable_cape"};

    static SolverSettings solveConfig;

    InflowFluctuation turb_pert_obj;

    ParticleRegistry particleStore;

    bool  m_tracers_enabled;

    void loadTracerInputs ();

    void seedTracers ( amrex::ParGDBBase*,
                             const amrex::Vector<std::unique_ptr<amrex::MultiFab>>&,
                             const double time);

    void reloadTracers ( amrex::ParGDBBase*, const std::string& );

    void advanceTracers ( int,
                        double,
                        amrex::Vector<amrex::Vector<amrex::MultiFab>>&,
                        const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& );



    static int verbose;
    static int mg_verbose;
    static bool fft_enabled;

    static int nan_scan_enabled;

    static int tally_interval;
    static int disturb_interval;
    static double tally_period;

    static OutputFormat volume_type_1;
    static OutputFormat volume_type_2;
    static OutputFormat slab_type_1;
    static OutputFormat slab_type_2;

    int file_name_digits = 5;
    bool real_time_in_pltname = false;

    static amrex::Vector<amrex::Vector<std::string>> init_data_paths;
    static amrex::Vector<amrex::Vector<int>> nc_init_file_read_flags;
    static amrex::Vector<amrex::Vector<double>> init_data_start_times;
    static amrex::Vector<amrex::Vector<int>> nc_init_file_tagged_flags;

    static std::string lateral_bdy_path;
    int forcing_width{0};
    bool bdy_extrap_w{true};

    static std::string lower_bdy_path;

    static amrex::Vector<std::string> lower_bdy_paths_by_level;

    bool        metsrc_debug_quiescent{false};
    bool        metsrc_debug_isothermal{false};
    bool        metsrc_debug_dry{false};
    bool        metsrc_debug_surfpress{false};
    bool        metsrc_debug_mapscale{false};
    bool        metsrc_interp_theta{false};
    bool        metsrc_basic_linear{false};
    bool        metsrc_use_below_surface{true};
    bool        metsrc_use_surface{true};
    bool        metsrc_retain_surface{false};
    amrex::Real metsrc_proximity{amrex::Real(500.0)};
    int         metsrc_interp_order{2};
    int         metsrc_force_surface_k{6};

    bool        write_atmsimbdy{false};
    bool        use_atmsimbdy{false};
    std::string atmsimbdy_file{"atmsimbdy"};
    int         nvars_atmsimbdy{0};

    amrex::Vector<amrex::BoxArray> ba_line;
    amrex::Vector<amrex::BoxArray> ba2d;

    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> column_k_range;

    amrex::Vector<amrex::Array<std::unique_ptr<amrex::iMultiFab>,AMREX_SPACEDIM+1>> iface_implicit_masks;

    const amrex::iMultiFab& get_cf_solve_mask (int lev, int which, const amrex::BoxArray& ba,
                                                  const amrex::DistributionMapping& dm,
                                                  const amrex::IntVect& ng);

    static constexpr int column_k_range_lo_sentinel = std::numeric_limits<int>::min()/2;
    static constexpr int column_k_range_hi_sentinel = std::numeric_limits<int>::max()/2;

    void compute_column_k_span (int lev, const amrex::BoxArray& ba,
                                const amrex::DistributionMapping& dm);

    static bool is_vertically_partitioned (const amrex::BoxArray& ba);

    ReferenceStateParams meso_bsp;

    std::unique_ptr<amrex::MultiFab> meso_C1H;
    std::unique_ptr<amrex::MultiFab> meso_C2H;
    std::unique_ptr<amrex::MultiFab> meso_C1F;
    std::unique_ptr<amrex::MultiFab> meso_C2F;
    std::unique_ptr<amrex::MultiFab> meso_MUB;
    std::unique_ptr<amrex::MultiFab> meso_RDNW;
    std::unique_ptr<amrex::MultiFab> meso_PHB;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> mf_surface_pressure;

    static int         emit_boundary_planes;
    static int         boundary_snap_interval;
    static double boundary_snap_period;
    static double boundary_snap_start;

    static int          boundary_plane_input_count;

    static int dens_hse_grow_width;
    static int pres_hse_grow_width;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> rhotheta_forcing;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> rhoqt_forcing;

    amrex::Vector<           amrex::Vector<amrex::Real> > host_subsidence_w;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real> > d_subsidence_w;

    amrex::Vector<           amrex::Vector<amrex::Real> > host_geostrophic_u;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real> > dev_geo_wind_u;

    amrex::Vector<           amrex::Vector<amrex::Real> > host_geostrophic_v;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real> > dev_geo_wind_v;

    void fill_geostrophic_levels (const std::string input_file,
                                amrex::Vector<amrex::Real>& geo_wind_u,
                                amrex::Gpu::DeviceVector<amrex::Real>& u_geos_dev,
                                amrex::Vector<amrex::Real>& geo_wind_v,
                                amrex::Gpu::DeviceVector<amrex::Real>& v_geos_dev,
                                const amrex::Geometry& lgeom,
                                const amrex::Vector<amrex::Real>& zlev_stag_vec);

    amrex::Vector<amrex::Vector<amrex::Vector<amrex::Real> > > host_damping_ptrs;
    amrex::Vector<amrex::Vector<amrex::Vector<amrex::Real> > > host_absorber_ptrs;

    amrex::Vector<amrex::Vector<amrex::Real> > host_taper_ptrs;
    amrex::Vector<amrex::Vector<amrex::Real> > host_taper_stag_ptrs;

    amrex::Vector<amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real> > > d_rayleigh_profiles;
    amrex::Vector<amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real> > > d_sponge_profiles;

    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real> > d_sinesq_profiles;
    amrex::Vector<amrex::Gpu::DeviceVector<amrex::Real> > d_sinesq_staggered_profiles;

    amrex::Vector<amrex::Real> plane_mean_density;
    amrex::Vector<amrex::Real> plane_mean_temperature;
    amrex::Vector<amrex::Real> plane_mean_pressure;
    amrex::Vector<amrex::Real> plane_mean_vapor;
    amrex::Vector<amrex::Real> plane_mean_cloud;

    amrex::Gpu::DeviceVector<amrex::Real> d_horiz_mean_density;
    amrex::Gpu::DeviceVector<amrex::Real> d_horiz_mean_temperature;
    amrex::Gpu::DeviceVector<amrex::Real> d_horiz_mean_pressure;
    amrex::Gpu::DeviceVector<amrex::Real> d_horiz_mean_qv;
    amrex::Gpu::DeviceVector<amrex::Real> d_horiz_mean_qc;

    void setup_refine_criteria ();

    std::unique_ptr<BoundaryPlaneWriter> m_plane_writer  = nullptr;
    std::unique_ptr<BoundaryPlaneReader>  m_plane_reader  = nullptr;
    amrex::Vector<std::unique_ptr<SurfaceBoundary>>     m_SurfaceLayer;
    amrex::Vector<std::unique_ptr<CanopyDrag>> m_canopy_drag;

    std::unique_ptr<CylinderMassInjector> m_mass_injector = nullptr;





    static amrex::Vector<RefineRule> refine_criteria_list;

    amrex::Vector<amrex::Vector<amrex::BoxArray>> subdomains;

    amrex::Vector<amrex::Real> min_vert_spacing;

    static AMREX_FORCE_INLINE
    int
    NeededGhostWidth (const SolverSettings& sc)
    {
        int ngrow = 2;

        if (sc.use_numeric_mixing) {
            ngrow = 3;
        }

        if (sc.terrain_mode == TerrainKind::EB) {
            ngrow = 4;
            return ngrow;
        }

        auto stencil_halo_depth = [] (AdvectionMethod t) {
            switch (t) {
                case AdvectionMethod::Symmetric_6th:
                case AdvectionMethod::Upwind_Quintic:
                case AdvectionMethod::Nonosc_5:
                case AdvectionMethod::Nonosc_5Z: return 3;
                case AdvectionMethod::Nonosc_7:
                case AdvectionMethod::Nonosc_7Z: return 4;
                default:               return 2;
            }
        };
        const auto& ac = sc.advectionSettings;
        for (const AdvectionMethod t : {ac.dynamics_horizontal_scheme,    ac.dynamics_vertical_scheme,
                                ac.dry_scalar_horizontal_scheme,   ac.dry_scalar_vertical_scheme,
                                ac.moist_scalar_horizontal_scheme, ac.moist_scalar_vertical_scheme}) {
            ngrow = std::max(ngrow, stencil_halo_depth(t));
        }

        return ngrow;
    }

    AMREX_FORCE_INLINE
    amrex::YAFluxRegister* getRefluxLedger (int lev)
    {
        if (advective_flux_register[lev]) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                advective_flux_register[lev]->getCrseData().boxArray()        == grids[lev-1] &&
                advective_flux_register[lev]->getCrseData().DistributionMap() == dmap[lev-1],
                "The advective flux register was built from an earlier BoxArray of its coarse level");
        }
        return advective_flux_register[lev].get();
    }

    AMREX_FORCE_INLINE
    std::ostream&
    DataLog (int i)
    {
        return *datalog[i];
    }

    AMREX_FORCE_INLINE
    std::ostream&
    DerivedDataLogStream (int i)
    {
        return *derived_log_streams[i];
    }

    AMREX_FORCE_INLINE
    int
    NumDataLogs () noexcept
    {
        return static_cast<int>(datalog.size());
    }

    AMREX_FORCE_INLINE
    int
    CountDerivedLogs () noexcept
    {
        return static_cast<int>(derived_log_streams.size());
    }


    static double cpuClockStart;
    static double carryCpuSeconds;

    static double
    getAggregateCoreSeconds ()
    {
      int workerCount = amrex::ParallelDescriptor::NProcs();
#ifdef _OPENMP
      workerCount = workerCount * omp_get_max_threads();
#endif

      double T =
        workerCount * (amrex::ParallelDescriptor::second() - cpuClockStart) +
        carryCpuSeconds;

      return T;
    }

    void setRecordDataInfo (int i, const std::string& filename)
    {
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            datalog[i] = std::make_unique<std::fstream>();
            datalog[i]->open(filename.c_str(),std::ios::out|std::ios::app);
            if (!datalog[i]->good()) {
                amrex::FileOpenFailed(filename);
            }
        }
        amrex::ParallelDescriptor::Barrier("ATMSIM::setRecordDataInfo");
    }

    void setDerLogInfo (int i, const std::string& filename)
    {
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            derived_log_streams[i] = std::make_unique<std::fstream>();
            derived_log_streams[i]->open(filename.c_str(),std::ios::out|std::ios::app);
            if (!derived_log_streams[i]->good()) {
                amrex::FileOpenFailed(filename);
            }
        }
        amrex::ParallelDescriptor::Barrier("ATMSIM::setDerLogInfo");
    }

    void setEnergyLogInfo (int i, const std::string& filename)
    {
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            energy_log_list[i] = std::make_unique<std::fstream>();
            energy_log_list[i]->open(filename.c_str(),std::ios::out|std::ios::app);
            if (!energy_log_list[i]->good()) {
                amrex::FileOpenFailed(filename);
            }
        }
        amrex::ParallelDescriptor::Barrier("ATMSIM::setEnergyLogInfo");
    }

    void setAcousticLogInfo (const std::string& filename)
    {
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            acoustic_energy_stream = std::make_unique<std::fstream>();
            acoustic_energy_stream->open(filename.c_str(),std::ios::out|std::ios::app);
            if (!acoustic_energy_stream->good()) {
                amrex::FileOpenFailed(filename);
            }
        }
        amrex::ParallelDescriptor::Barrier("ATMSIM::setAcousticLogInfo");
    }

    int line_probe_interval = -1;
    int sheet_sampling_interval = -1;
    amrex::Real line_sample_period = -one;
    amrex::Real sheet_sampling_per = -one;
    double line_sample_onset_time = 0.0;
    double sheet_sampling_start_time = 0.0;
    std::unique_ptr<LineProbeSet> line_probe = nullptr;
    std::unique_ptr<LineProbeSet> sample_line_obj = nullptr;
    std::unique_ptr<LineProbeSet> sample_point_obj = nullptr;
    std::unique_ptr<PlaneProbeSet> sheet_sampler = nullptr;

    int station_stride_steps = -1;
    amrex::Real station_stride_period = -one;
    double station_stride_start = 0.0;
    std::unique_ptr<ProbeSampler> station_sampler_obj = nullptr;
    amrex::Vector<std::string> station_fields_3d;
    amrex::Vector<std::string> station_fields_2d;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> station_ib_floor;

    std::unique_ptr<ObsRelax> obs_relax = nullptr;

    amrex::Vector<std::unique_ptr<std::fstream> >       datalog;
    amrex::Vector<std::unique_ptr<std::fstream> >   derived_log_streams;
    amrex::Vector<std::unique_ptr<std::fstream> > energy_log_list;
    amrex::Vector<std::string>       datalogname;
    amrex::Vector<std::string>   derived_log_names;
    amrex::Vector<std::string> energy_log_names;

    bool do_acoustic_record = false;
    std::unique_ptr<std::fstream> acoustic_energy_stream;
    std::string acoustic_energy_path;
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> acoustic_ref_drift{{amrex::Real(0),amrex::Real(0),amrex::Real(0)}};
    std::unique_ptr<amrex::MultiFab> acoustic_ps_earlier;
    double acoustic_ps_earlier_time = 0.0;

    [[nodiscard]] std::string DataLogName (int i) const noexcept { return datalogname[i]; }
    [[nodiscard]] std::string DerivedDataLogName (int i) const noexcept { return derived_log_names[i]; }

    amrex::Vector<std::unique_ptr<eb_>> eb;

    amrex::Vector<const amrex::EB2::IndexSpace*> eb_index_space;

    const amrex::EB2::IndexSpace* building_fit_index_space = nullptr;

    amrex::Vector<std::unique_ptr<amrex::FArrayBox>> building_roof_fields;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> obstacle_top_heights;

    [[nodiscard]] bool native_fc_factories_on () const noexcept {
        return USE_FACE_CENTERED_FACTORY &&
            !(solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing &&
              (solveConfig.terrain_mode == TerrainKind::StaticConforming ||
               solveConfig.terrain_mode == TerrainKind::None) &&
              !solveConfig.buildings_face_factories);
    }

    [[nodiscard]] eb_ const& get_level_embedded_boundary (int lev) const noexcept {
        AMREX_ASSERT(lev >= 0 && lev < eb.size() && eb[lev] != nullptr);
        return *eb[lev];
    }

    [[nodiscard]] amrex::EBFArrayBoxFactory const&
    EBFactory (int lev) const noexcept {
        AMREX_ASSERT(lev >= 0 && lev < eb.size() && eb[lev] != nullptr);
        AMREX_ASSERT(eb[lev]->get_readonly_eb_factory() != nullptr);
        return *(eb[lev]->get_readonly_eb_factory());
    }

    [[nodiscard]] static int eb_basic_grow_width ()
    { return 5; }

    [[nodiscard]] static int eb_volume_grow_width ()
    { return 5; }

    [[nodiscard]] static int eb_full_grow_width ()
    { return 4; }


public:
    void emitJobInfo (const std::string& dir,
                       atmsim_provenance::ArtifactKind written_kind,
                       int written_step,
                       double written_time_seconds) const;
    static void emitBuildInfo (std::ostream& os);
    static void emitBuildInfoJSON (std::ostream& os);
    static void emitBuildInfoYAML (std::ostream& os);

    static void emit_banner (MPI_Comm  , std::ostream&  );
    static void print_usage (MPI_Comm  , std::ostream&  );
    static void emit_error (MPI_Comm  , const std::string& msg);
    static void report_summary (std::ostream&);
    static void emit_lib_list (std::ostream&  );
};

#endif
