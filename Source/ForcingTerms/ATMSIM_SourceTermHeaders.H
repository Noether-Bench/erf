#ifndef ATMSIM_INTEGRATION_H_
#define ATMSIM_INTEGRATION_H_

#include <AMReX_MultiFab.H>
#include <AMReX_EBMultiFabUtil.H>
#include <AMReX_TableData.H>

#include "AtmSim_StateData.H"
#include "AtmSim_SoundingInput.H"
#include "AtmSim_ForcingData.H"
#include "AtmSim_TurbPerturb.H"
#include "ATMSIM_EMBBOUND.H"
#include "AtmSim_BoundaryPlaneReader.H"

void build_buoyancy (int level,
                    const amrex::Vector<amrex::MultiFab>& S_data,
                    const               amrex::MultiFab & primitive_state,
                    const               amrex::MultiFab & qt,
                    amrex::MultiFab& buoy_force,
                    const amrex::Geometry geom,
                    const SolverSettings& solveConfig,
                    const amrex::MultiFab& background_state,
                    const int n_micro_vars,
                    const eb_& ebfact,
                    const int basedensityweighted);

void set_pressure_from_state (const amrex::MultiFab& cons,
                             amrex::MultiFab& p,
                             int ngrow,
                             bool moisture_active,
                             int domain_klo);

void make_pressure_grad_pert (int level,
                      const SolverSettings& solveConfig,
                      const amrex::Geometry& geom,
                      amrex::Vector<amrex::MultiFab>& S_data,
                      const amrex::MultiFab& background_state,
                      const amrex::MultiFab& qt,
                      const amrex::MultiFab& z_phys_center,
                      amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                      const eb_& ebfact,
                      amrex::Vector<amrex::MultiFab>& pressure_grad);

void compute_pressure_gradient (int lev,
                    const amrex::MultiFab& p,
                    const amrex::Geometry& geom,
                    const amrex::MultiFab& z_phys_center,
                    amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                    const eb_& ebfact,
                    amrex::Vector<amrex::MultiFab>& pressure_grad,
                    const SolverSettings& solveConfig);

void compute_pressure_gradient_xy (const amrex::MultiFab& p,
                       const amrex::Geometry& geom,
                       const amrex::MultiFab& z_phys_center,
                       amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                       const eb_& ebfact,
                       amrex::Vector<amrex::MultiFab>& pressure_grad,
                       const SolverSettings& solveConfig);

void compute_pressure_gradient_z (const amrex::MultiFab& p,
                      const amrex::Geometry& geom,
                      const amrex::MultiFab& z_phys_center,
                      const eb_& ebfact,
                      amrex::Vector<amrex::MultiFab>& pressure_grad,
                      const SolverSettings& solveConfig,
                      bool use_heights_cc,
                      bool wraps_z = false);

void compute_pressure_gradient_hse (const amrex::MultiFab& p,
                        const amrex::MultiFab& density_pert,
                        const amrex::Geometry& geom,
                        const amrex::MultiFab& z_phys_center,
                        amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                        amrex::Vector<amrex::MultiFab>& pressure_grad,
                        const SolverSettings& solveConfig);

void assemble_source_terms (int level, int nrk,
                   double dt, double time,
                   const amrex::Vector<amrex::MultiFab>& S_data,
                   const amrex::MultiFab& primitive_state,
                         amrex::MultiFab& cell_center_source,
                   const amrex::MultiFab& background_state,
                   const amrex::MultiFab* z_phys_center,
                   const amrex::MultiFab& xvel,
                   const amrex::MultiFab& yvel,
                   const amrex::MultiFab& zvel,
                   const amrex::MultiFab* heat_rate_mf,
                   amrex::MultiFab* terrain_mask_mf,
                   const amrex::Geometry geom,
                   const SolverSettings& solveConfig,
                   amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                   const amrex::MultiFab* rhotheta_forcing,
                   const amrex::MultiFab* rhoqt_forcing,
                   const amrex::Real* dptr_zvel_base_sub,
                   const amrex::Vector<amrex::Real*> d_damp_target_ptrs_at_lev,
                   const amrex::Real* sine_squared_at_lev_d,
                   InflowFluctuation& turb_pert_obj,
                   const amrex::Table1D<amrex::Real> density_plane_avg,
                   const amrex::Table1D<amrex::Real> temp_horiz_mean,
                   const amrex::MultiFab* canopy_drag_mf,
                   const amrex::MultiFab* q_cell_prev,
                   bool is_slow_stage,
                   amrex::MultiFab* immersed_wall_heat_flux = nullptr,
                   amrex::MultiFab* immersed_wall_tke_target = nullptr,
                   amrex::MultiFab* immersed_wall_moisture_flux = nullptr);


void make_momentum_sources (int level,
                       double time,
                       double dt,
                       const amrex::Vector<amrex::MultiFab>& S_data,
                       const amrex::MultiFab* z_phys_nd,
                       const amrex::MultiFab* z_phys_center,
                             amrex::Vector<amrex::Real>& stretch_dz_host,
                       const amrex::MultiFab& xvel,
                       const amrex::MultiFab& yvel,
                       const amrex::MultiFab& zvel,
                             amrex::MultiFab& x_momentum_source,
                             amrex::MultiFab& y_momentum_source,
                             amrex::MultiFab& z_momentum_source,
                       const amrex::MultiFab& background_state,
                             amrex::MultiFab* canopy_drag_mf,
                             amrex::MultiFab* terrain_mask_mf,
                             amrex::MultiFab* mf_blank_xface,
                             amrex::MultiFab* mf_blank_yface,
                             amrex::MultiFab* mf_blank_zface,
                             amrex::MultiFab* cosLatitude_mf,
                             amrex::MultiFab* sinLatitude_mf,
                       const amrex::Geometry geom,
                       const SolverSettings& solveConfig,
                             amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                       const amrex::Real* dptr_density_theta_src,
                       const amrex::Real* dptr_density_moist_src,
                       const amrex::Real* dptr_zvel_base_sub,
                       const amrex::Vector<amrex::Real*> d_damp_target_ptrs_at_lev,
                       const amrex::Real* sine_squared_at_lev_d,
                       const amrex::Real* sine_squared_stag_at_lev_d,
                       const amrex::Vector<amrex::Real*> device_sponge_pointers_at_lev,
                       const amrex::Vector<amrex::MultiFab>* predicted_state_at_lev,
                       const InputProfileData& sounding_profile_data,
                       const LsForceData& lsforce_data,
                       std::unique_ptr<amrex::MultiFab>& lsforce_tendencies,
                       const eb_& ebfact,
                       bool is_slow_stage,
                       double level_birth_time);

void apply_thin_body_forcing (amrex::MultiFab& x_momentum_source,
                            amrex::MultiFab& y_momentum_source,
                            amrex::MultiFab& z_momentum_source,
                            std::unique_ptr<amrex::iMultiFab>& xface_mask_lev,
                            std::unique_ptr<amrex::iMultiFab>& yface_mask_lev,
                            std::unique_ptr<amrex::iMultiFab>& zface_mask_lev,
                            std::unique_ptr<amrex::MultiFab>& xmom_correction_lev,
                            std::unique_ptr<amrex::MultiFab>& ymom_correction_lev,
                            std::unique_ptr<amrex::MultiFab>& zmom_correction_lev);

void ApplyAbsorberZoneBCsForCC (const SpongeSettings& absorbSettings,
                              const amrex::Geometry geom,
                              const amrex::Box& bx,
                              const amrex::Array4<amrex::Real>& cell_tendency,
                              const amrex::Array4<const amrex::Real>& cell_values,
                              const amrex::Array4<const amrex::Real>& r0,
                              const amrex::Array4<const amrex::Real>& th0,
                              const amrex::Array4<const amrex::Real>& qv0,
                              const amrex::Array4<const amrex::Real>& z_phys_center,
                              int n_micro_vars);

void ApplyAbsorberZoneBCsForMom (const SpongeSettings& absorbSettings,
                               const amrex::Geometry geom,
                               const amrex::Box& tbx,
                               const amrex::Box& tby,
                               const amrex::Box& tbz,
                               const amrex::Array4<amrex::Real>& x_momentum_tendency,
                               const amrex::Array4<amrex::Real>& y_momentum_tendency,
                               const amrex::Array4<amrex::Real>& z_momentum_tendency,
                               const amrex::Array4<const amrex::Real>& x_momentum_arr,
                               const amrex::Array4<const amrex::Real>& y_momentum_arr,
                               const amrex::Array4<const amrex::Real>& rho_zface_store,
                               const amrex::Array4<const amrex::Real>& r0,
                               const amrex::Array4<const amrex::Real>& z_phys_nd,
                               const amrex::Array4<const amrex::Real>& z_phys_center);

void ApplyAbsorberZoneBCsForMom_ReadFromFile (const SpongeSettings& absorbSettings,
                                              const amrex::Geometry geom,
                                              const amrex::Box& tbx,
                                              const amrex::Box& tby,
                                              const amrex::Array4<const amrex::Real>& cell_values,
                                              const amrex::Array4<const amrex::Real>& z_phys_center,
                                              const amrex::Array4<amrex::Real>& x_momentum_tendency,
                                              const amrex::Array4<amrex::Real>& y_momentum_tendency,
                                              const amrex::Array4<const amrex::Real>& x_momentum_arr,
                                              const amrex::Array4<const amrex::Real>& y_momentum_arr,
                                              const amrex::Vector<amrex::Real*> device_sponge_pointers_at_lev);

void ApplyBoundaryForcing_FromForecast (const SolverSettings& solveConfig,
                                 const amrex::Geometry geom,
                                 const amrex::Box& tbx,
                                 const amrex::Box& tby,
                                 const amrex::Box& tbz,
                                 const amrex::Array4<const amrex::Real>& z_phys_nd,
                                 const amrex::Array4<amrex::Real>& x_momentum_tendency,
                                 const amrex::Array4<amrex::Real>& y_momentum_tendency,
                                 const amrex::Array4<amrex::Real>& z_momentum_tendency,
                                 const amrex::Array4<const amrex::Real>& x_momentum_arr,
                                 const amrex::Array4<const amrex::Real>& y_momentum_arr,
                                 const amrex::Array4<const amrex::Real>& rho_zface_store,
                                 const amrex::Array4<const amrex::Real>& rho_u_ref_state,
                                 const amrex::Array4<const amrex::Real>& rho_v_ref_state,
                                 const amrex::Array4<const amrex::Real>& rho_w_ref_state,
                                 const amrex::Array4<const amrex::Real>& cons_ref_state);

#endif
