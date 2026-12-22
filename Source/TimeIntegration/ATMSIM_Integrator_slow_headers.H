#ifndef ATMSIM_SLOW_INTEGRATION_H_
#define ATMSIM_SLOW_INTEGRATION_H_

#include "AMReX_MultiFab.H"
#include "AMReX_BCRec.H"
#include "AMReX_YAFluxRegister.H"
#include "AMReX_MultiCutFab.H"
#include "AMReX_EBMultiFabUtil.H"

#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_Advection.H"
#include "AtmSim_Diffusion.H"
#include "AtmSim_EddyViscosity.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_HorizontalTiles.H"
#include "ATMSIM_EMBBOUND.H"
#include "AtmSim_BoundaryPlaneReader.H"
#include "CaseSetup/ATMSIM_CloudChamber.H"

class ScalarBudgetLedger;

namespace atmsim_ancillary { class AncillaryInertTracer; }
namespace atmsim_sbm {
class SBMLevelStore;
class SBMSpectralDriver;
struct SBMAMRCoarseSnapshot;
}

class ClosureDriver;

inline amrex::Real
StageBlendWeight (int nrk, int level, const SolverSettings& solveConfig)
{
    if (solveConfig.compressibility_mode[level] != CompressionMode::DensityEvolving) {
        if (solveConfig.stepping_scheme[level] == IntegratorKind::RK2) {
            return amrex::Real(0.5);
        }
        return (!((nrk == 1)) ? (amrex::Real(0.)) : (amrex::Real(1.)));
    }
    return (nrk == 2) ? amrex::Real(1.) : amrex::Real(0.);
}

inline amrex::Real
FluxRegisterStageWeight (int nrk, int level, int finest_level, const SolverSettings& solveConfig)
{
    if (solveConfig.coupling_mode != FeedbackMode::Feedback || finest_level == 0) {
        return amrex::Real(0.);
    }
    return StageBlendWeight(nrk, level, solveConfig);
}

inline bool
IsFluxRegisterStage (int nrk, int level, int finest_level, const SolverSettings& solveConfig)
{
    return FluxRegisterStageWeight(nrk, level, finest_level, solveConfig) > amrex::Real(0.);
}

void atmsim_make_tau_terms (int level, int nrk,
                         const amrex::Vector<amrex::BCRec>& domain_bc_records,
                         const amrex::MultiFab& z_phys_nd,
                         amrex::Vector<amrex::MultiFab>& S_data,
                         const amrex::MultiFab& xvel,
                         const amrex::MultiFab& yvel,
                         const amrex::MultiFab& zvel,
                         amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev,
                         amrex::Vector<std::unique_ptr<amrex::MultiFab>>& implicit_tau_corr_lev,
                               amrex::MultiFab* StrainRateSq,
                               amrex::MultiFab* turbDiffusivity,
                         const amrex::Geometry geom,
                         const SolverSettings& solveConfig,
                         const amrex::Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                         amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                         const amrex::MultiFab& detJ,
                         amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                         const amrex::MultiFab& ax,
                         const amrex::MultiFab& ay,
                         const amrex::MultiFab& az,
                         const eb_& ebfact,
                         const amrex::MultiFab* immersed_wall_xzface = nullptr,
                         const amrex::MultiFab* immersed_wall_yzface = nullptr,
                         const amrex::MultiFab* wall_dist_mf = nullptr);

void transfer_surface_tau_corr (amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev,
                                    amrex::Vector<std::unique_ptr<amrex::MultiFab>>& implicit_tau_corr_lev);

void atmsim_slow_rhs_pre (int level, int finest_level, int nrk,
                      double dt,
                      amrex::Vector<amrex::MultiFab>& S_rhs,
                      amrex::Vector<amrex::MultiFab>& S_old,
                      amrex::Vector<amrex::MultiFab>& S_data,
                              const amrex::MultiFab & primitive_state,
                              const amrex::MultiFab & qt,
                            amrex::MultiFab& mean_xmom,
                            amrex::MultiFab& mean_ymom,
                            amrex::MultiFab& mean_zmom,
                      const amrex::Array<const amrex::MultiFab*,AMREX_SPACEDIM>& upwind_dir_mfs,
                      amrex::MultiFab* exner_adv_rt,
                      const amrex::MultiFab& xvel,
                      const amrex::MultiFab& yvel,
                      const amrex::MultiFab& zvel,
                      std::unique_ptr<amrex::MultiFab>& z_t,
                      const amrex::MultiFab& center_source,
                      const amrex::MultiFab& xmom_forcing,
                      const amrex::MultiFab& ymom_forcing,
                      const amrex::MultiFab& zmom_forcing,
                      const amrex::MultiFab& buoy_force,
                      const amrex::MultiFab* zmom_crse_mf,
                      amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev,
                      amrex::Vector<std::unique_ptr<amrex::MultiFab>>& implicit_tau_corr_lev,
                      amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>& embedded_stress,
                            amrex::MultiFab* StrainRateSq,
                            amrex::MultiFab* turbDiffusivity,
                            amrex::MultiFab* HeatFluxX,
                            amrex::MultiFab* HeatFluxY,
                            amrex::MultiFab* HeatFluxZ,
                            amrex::MultiFab* sfs_vapor_xflux,
                            amrex::MultiFab* sfs_vapor_yflux,
                            amrex::MultiFab* sfs_vapor_zflux,
                            amrex::MultiFab* sfs_cloud_zflux,
                            amrex::MultiFab* TkeSinkMF,
                            amrex::MultiFab* mf_face_flux_out,
                            amrex::MultiFab* Heatflux3_EB,
                      const amrex::Geometry geom,
                      const SolverSettings& solveConfig,
                      const amrex::Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                      const amrex::Gpu::DeviceVector<amrex::BCRec>& domain_bc_records_d,
                      const amrex::Vector<amrex::BCRec>& domain_bc_records,
                      const amrex::MultiFab& z_phys_nd,
                      const amrex::MultiFab& z_phys_center,
                      const amrex::MultiFab& ax,
                      const amrex::MultiFab& ay,
                      const amrex::MultiFab& az,
                      const amrex::MultiFab& dJ,
                      amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                      amrex::Vector<amrex::MultiFab>& pressure_grad,
                      amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                      const eb_& ebfact,
                      const amrex::Vector<amrex::iMultiFab>& phys_boundary_mask,
                      ClosureDriver* shoc_driver_lev,
                      amrex::YAFluxRegister* fr_as_crse,
                      amrex::YAFluxRegister* fr_as_fine,
                      const amrex::MultiFab* vessel_ref_state,
                      const atmsim_cloud_chamber::Config* chamber_setup,
                      ScalarBudgetLedger* stage_budget_tracker,
                      const amrex::MultiFab* immersed_wall_xzface = nullptr,
                      const amrex::MultiFab* immersed_wall_yzface = nullptr,
                      const amrex::MultiFab* immersed_wall_zface = nullptr,
                      const amrex::MultiFab* immersed_wall_heat_flux = nullptr,
                      const amrex::MultiFab* wall_dist_mf = nullptr);

void atmsim_slow_rhs_post (int level, int finest_level, int nrk,
                       double step_t_before,
                       double stage_in_time,
                       double stage_out_time,
                       double dt,
                       int n_micro_vars,
                       amrex::Vector<amrex::MultiFab>& S_rhs,
                       amrex::Vector<amrex::MultiFab>& S_old,
                       amrex::Vector<amrex::MultiFab>& S_new,
                       amrex::Vector<amrex::MultiFab>& S_data,
                       const amrex::MultiFab& primitive_state,
                             amrex::MultiFab& mean_xmom,
                             amrex::MultiFab& mean_ymom,
                             amrex::MultiFab& mean_zmom,
                       const amrex::Array<const amrex::MultiFab*,AMREX_SPACEDIM>& upwind_dir_mfs,
                       const amrex::MultiFab& xvel,
                       const amrex::MultiFab& yvel,
                       const amrex::MultiFab& zvel,
                       const amrex::MultiFab& source,
                             amrex::MultiFab* terrain_mask_mf,
                             amrex::MultiFab* mf_blank_xface,
                             amrex::MultiFab* mf_blank_yface,
                             amrex::MultiFab* mf_blank_zface,
                       const amrex::MultiFab* StrainRateSq,
                       const amrex::MultiFab* turbDiffusivity,
                             amrex::MultiFab* HeatFluxX,
                             amrex::MultiFab* HeatFluxY,
                             amrex::MultiFab* HeatFluxZ,
                             amrex::MultiFab* sfs_vapor_xflux,
                             amrex::MultiFab* sfs_vapor_yflux,
                             amrex::MultiFab* sfs_vapor_zflux,
                             amrex::MultiFab* sfs_cloud_zflux,
                             amrex::MultiFab* TkeSinkMF,
                             amrex::MultiFab* StressXZ,
                             amrex::MultiFab* StressYZ,
                       const amrex::Geometry geom,
                       const SolverSettings& solveConfig,
                       const amrex::Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                       const amrex::Gpu::DeviceVector<amrex::BCRec>& domain_bc_records_d,
                       const amrex::Vector<amrex::BCRec>& domain_bc_records,
                       std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                       std::unique_ptr<amrex::MultiFab>& z_phys_center,
                       std::unique_ptr<amrex::MultiFab>& ax,
                       std::unique_ptr<amrex::MultiFab>& ay,
                       std::unique_ptr<amrex::MultiFab>& az,
                       std::unique_ptr<amrex::MultiFab>& jac_old,
                       amrex::MultiFab* jac_new,
                       amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                       amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                       const eb_& ebfact,
                       const amrex::iMultiFab& phys_boundary_mask,
                       ClosureDriver* shoc_driver_lev,
                       amrex::YAFluxRegister* fr_as_crse,
                       amrex::YAFluxRegister* fr_as_fine,
                       std::unique_ptr<BoundaryPlaneReader>& m_plane_reader,
                       const amrex::MultiFab* vessel_ref_state,
                       const atmsim_cloud_chamber::Config* chamber_setup,
                       ScalarBudgetLedger* stage_budget_tracker,
                       atmsim_ancillary::AncillaryInertTracer* passive_tracer_model,
                       atmsim_sbm::SBMLevelStore* sbm_state_mgr,
                       atmsim_sbm::SBMSpectralDriver* sbm_transport_obj,
                       const amrex::MultiFab* immersed_wall_zface = nullptr,
                       const amrex::MultiFab* immersed_wall_tke_target = nullptr,
                       const amrex::MultiFab* immersed_wall_moisture_flux = nullptr,
                       const atmsim_sbm::SBMAMRCoarseSnapshot* bin_micro_parent_stage = nullptr);

#endif
