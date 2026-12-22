#ifndef ATMSIM_FAST_INTEGRATION_H_
#define ATMSIM_FAST_INTEGRATION_H_

#include <AMReX_MultiFab.H>
#include <AMReX_BCRec.H>
#include <AMReX_YAFluxRegister.H>
#include <AMReX_EBMultiFabUtil.H>

#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include <ATMSIM_TerrainGeometry.H>
#include <ATMSIM_HorizontalTiles.H>
#include <AtmSim_ProbCommon.H>

struct CoarseFineFaceFluxes {
    std::array<amrex::MultiFab*, AMREX_SPACEDIM>       rec {{AMREX_D_DECL(nullptr, nullptr, nullptr)}};
    amrex::MultiFab* recorded_omega     = nullptr;
    amrex::MultiFab* recorded_omega_old = nullptr;
    std::array<const amrex::MultiFab*, AMREX_SPACEDIM> tgt {{AMREX_D_DECL(nullptr, nullptr, nullptr)}};
    const amrex::MultiFab* tgt_vface_mf = nullptr;
    std::array<const amrex::MultiFab*, 2> cmp {{nullptr, nullptr}};
    std::array<amrex::Real, 2> mismatch_fac {{amrex::Real(1), amrex::Real(1)}};
};

void atmsim_substep_NS (int step, int nrk, int level, int finest_level,
                     amrex::Vector<amrex::MultiFab >& state_slow_rhs,
                     const amrex::Vector<amrex::MultiFab >& state_prev,
                     amrex::Vector<amrex::MultiFab >& S_rk_state,
                     const amrex::MultiFab& S_rk_prim,
                     const amrex::MultiFab& qt,
                     const amrex::MultiFab& pi_rk,
                     const amrex::MultiFab& fast_terms,
                     amrex::Vector<amrex::MultiFab >& S_data,
                           amrex::MultiFab& lagged_rt_increment,
                           amrex::MultiFab& mean_xmom,
                           amrex::MultiFab& mean_ymom,
                        amrex::MultiFab& mean_zmom,
                     const amrex::MultiFab& center_source,
                     const amrex::MultiFab& xmom_forcing,
                     const amrex::MultiFab& ymom_forcing,
                     const amrex::MultiFab& zmom_forcing,
                     const amrex::Geometry geom,
                     const amrex::Real gravity,
                     amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                     const double fast_timestep,
                     const amrex::Real avg_weight_inv,
                     amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                     amrex::YAFluxRegister* fr_as_crse,
                     amrex::YAFluxRegister* fr_as_fine,
                     bool l_vapor_active, bool l_flux_corr, bool l_data_bc,
                     const amrex::Real* sine_squared_at_lev_d,
                     const amrex::Real l_sponge_rate,
                     const amrex::Real damp_coef,
                     const CoarseFineFaceFluxes& amr_face_fluxes,
                     const amrex::GpuArray<bool,4>& side_wall_flags);

void atmsim_substep_T (int step, int nrk, int level, int finest_level,
                    amrex::Vector<amrex::MultiFab >& state_slow_rhs,
                    const amrex::Vector<amrex::MultiFab >& state_prev,
                    amrex::Vector<amrex::MultiFab >& S_rk_state,
                    const amrex::MultiFab& S_rk_prim,
                    const amrex::MultiFab& qt,
                    const amrex::MultiFab& pi_rk,
                    const amrex::MultiFab& fast_terms,
                    amrex::Vector<amrex::MultiFab >& S_data,
                          amrex::MultiFab& lagged_rt_increment,
                          amrex::MultiFab& mean_xmom,
                          amrex::MultiFab& mean_ymom,
                       amrex::MultiFab& mean_zmom,
                    const amrex::MultiFab& center_source,
                    const amrex::MultiFab& xmom_forcing,
                    const amrex::MultiFab& ymom_forcing,
                    const amrex::MultiFab& zmom_forcing,
                    const amrex::Geometry geom,
                    const amrex::Real gravity,
                    std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                    std::unique_ptr<amrex::MultiFab>& jacobian_cc,
                    const amrex::MultiFab& ax,
                    const amrex::MultiFab& ay,
                    const double fast_timestep,
                    const amrex::Real avg_weight_inv,
                    amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                    amrex::YAFluxRegister* fr_as_crse,
                    amrex::YAFluxRegister* fr_as_fine,
                    bool l_vapor_active, bool l_flux_corr, bool l_data_bc,
                    const amrex::Real* sine_squared_at_lev_d,
                    const amrex::Real l_sponge_rate,
                    const amrex::Real damp_coef,
                    const CoarseFineFaceFluxes& amr_face_fluxes,
                    const amrex::GpuArray<bool,4>& side_wall_flags);

void atmsim_substep_MT (int step, int nrk, int level, int finest_level,
                     amrex::Vector<amrex::MultiFab >& state_slow_rhs,
                     const amrex::Vector<amrex::MultiFab >& state_prev,
                     amrex::Vector<amrex::MultiFab >& rk_data,
                     const amrex::MultiFab& rk_prim,
                     const amrex::MultiFab& qt,
                     const amrex::MultiFab& pi_rk,
                     const amrex::MultiFab& stage_pressure,
                     const amrex::MultiFab& fast_terms,
                     amrex::Vector<amrex::MultiFab >& S_data,
                           amrex::MultiFab& lagged_rt_increment,
                           amrex::MultiFab& mean_xmom,
                           amrex::MultiFab& mean_ymom,
                           amrex::MultiFab& mean_zmom,
                     const amrex::MultiFab& center_source,
                     const amrex::MultiFab& xmom_forcing,
                     const amrex::MultiFab& ymom_forcing,
                     const amrex::MultiFab& zmom_forcing,
                     const amrex::Geometry geom,
                     const amrex::Real gravity,
                     const bool use_lagged_rt_delta,
                     std::unique_ptr<amrex::MultiFab>& z_t_rk_mf,
                     const amrex::MultiFab* z_pert_mf,
                     std::unique_ptr<amrex::MultiFab>& z_phys_node_old,
                     std::unique_ptr<amrex::MultiFab>& z_node_new_mf,
                     std::unique_ptr<amrex::MultiFab>& z_phys_node_rk,
                     std::unique_ptr<amrex::MultiFab>& metric_jac_cell_old,
                     std::unique_ptr<amrex::MultiFab>& jacobian_cc_new,
                     std::unique_ptr<amrex::MultiFab>& metric_jac_cell_rk,
                     const double fast_timestep,
                     const amrex::Real avg_weight_inv,
                     amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                     amrex::YAFluxRegister* fr_as_crse,
                     amrex::YAFluxRegister* fr_as_fine,
                     bool l_vapor_active, bool l_flux_corr, bool l_data_bc,
                     const amrex::Real* sine_squared_at_lev_d,
                     const amrex::Real l_sponge_rate,
                     const amrex::Real damp_coef,
                     const amrex::GpuArray<bool,4>& side_wall_flags);

void fill_fast_terms (int level,
                       amrex::MultiFab& fast_terms,
                       amrex::Vector<amrex::MultiFab >& S_rk_state,
                       const amrex::MultiFab& S_rk_prim,
                       const amrex::MultiFab& pi_rk,
                       const amrex::Geometry geom,
                       const bool moisture_active,
                       const MeshType grid_kind,
                       const amrex::Real gravity,
                       const amrex::Real c_p,
                       std::unique_ptr<amrex::MultiFab>& jacobian_cc,
                       const double fast_timestep,
                       const amrex::Real acoustic_offcenter,
                       const amrex::MultiFab* z_phys_center,
                       const amrex::MultiFab* z_phys_nd,
                       const bool use_cc_face_metric,
                       const bool use_variable_offcenter,
                       const amrex::Real lambda,
                       amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2> &physical_bc_kind);

#endif
