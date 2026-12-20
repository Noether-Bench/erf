
#ifndef ATMSIM_EDDY_VISCOSITY_H_
#define ATMSIM_EDDY_VISCOSITY_H_

#include "AMReX_BCRec.H"
#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_NumConst.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_EMBBOUND.H"

namespace twohalf_edmf { class PblStateStore; }

void
ComputeMixingCoeff (double dt,
                           const amrex::MultiFab& xvel ,
                           const amrex::MultiFab& yvel ,
                           amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev,
                           amrex::MultiFab& state_working,
                           const amrex::MultiFab& wall_dist,
                           amrex::MultiFab& mixCoeffMf,
                           amrex::MultiFab& HeatFluxX,
                           amrex::MultiFab& HeatFluxY,
                           amrex::MultiFab& HeatFluxZ,
                           amrex::MultiFab& TkeSinkMF,
                           const amrex::Geometry& geom,
                           amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                           const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                           const std::unique_ptr<amrex::MultiFab>& z_surface_node,
                           const std::unique_ptr<amrex::MultiFab>& z_phys_center,
                           const SolverSettings& solveConfig,
                           std::unique_ptr<SurfaceBoundary>& FaceLayers,
                           const amrex::MultiFab* z_0,
                           const bool& on_fitted_terrain,
                           const bool& moisture_active,
                           int level,
                           const amrex::BCRec* edge_rec_ptr,
                           const eb_& ebfact,
                           bool vertical_only = false,
                           const amrex::MultiFab* heat_rate_mf = nullptr,
                           const amrex::MultiFab* terrain_mask_mf = nullptr,
                           const amrex::MultiFab* canopy_drag_mf = nullptr,
                           const amrex::MultiFab* Fire_heat_atm = nullptr,
                           twohalf_edmf::PblStateStore* edmf_level_states = nullptr);

void
ComputeMixingCoeffLES (amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev,
                              const amrex::MultiFab& state_working,
                              amrex::MultiFab& mixCoeffMf,
                              amrex::MultiFab& TkeSinkMF,
                              const amrex::Geometry& geom,
                              bool on_fitted_terrain,
                              amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                              const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                              const TurbulenceConfig& turbSettings,
                              const amrex::Real gravity_strength,
                              std::unique_ptr<SurfaceBoundary>& FaceLayers,
                              const MoistureSlots& humid_indices,
                              const amrex::MultiFab* xvel = nullptr,
                              const amrex::MultiFab* yvel = nullptr);

void
ComputeMixingCoeffRANS (int level,
                               amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev,
                               const amrex::MultiFab& state_working,
                               const amrex::MultiFab& wall_dist,
                               amrex::MultiFab& mixCoeffMf,
                               amrex::MultiFab& TkeSinkMF,
                               const amrex::Geometry& geom,
                               bool on_fitted_terrain,
                               const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                               const TurbulenceConfig& turbSettings,
                               const amrex::Real gravity_strength,
                               std::unique_ptr<SurfaceBoundary>& FaceLayers,
                               const amrex::MultiFab* z_0,
                               const ForestTurbClosure& canopy_params,
                               const amrex::MultiFab* canopy_drag_mf,
                               const amrex::MultiFab* blank_frac_mf = nullptr,
                               bool flat_wall_tke_on = false,
                               amrex::Real blank_frac_tol = amrex::Real(0.005),
                               amrex::Real blank_z0 = amrex::Real(0.0),
                               const amrex::MultiFab* xvel = nullptr,
                               const amrex::MultiFab* yvel = nullptr);

void
ComputeMixingCoeffLES_EB (amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev,
                              const amrex::MultiFab& state_working,
                              amrex::MultiFab& mixCoeffMf,
                              amrex::MultiFab& HeatFluxX,
                              amrex::MultiFab& HeatFluxY,
                              amrex::MultiFab& HeatFluxZ,
                              const amrex::Geometry& geom,
                              amrex::Vector<std::unique_ptr<amrex::MultiFab>>& mapfac,
                              const TurbulenceConfig& turbSettings,
                              const amrex::Real gravity_strength,
                              const SolverSettings& solveConfig,
                              std::unique_ptr<SurfaceBoundary>& FaceLayers,
                              const MoistureSlots& humid_indices,
                              const eb_& ebfact,
                              const amrex::MultiFab* xvel = nullptr,
                              const amrex::MultiFab* yvel = nullptr);

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeStrainRateSq (int& i, int& j, int& k,
               const amrex::Array4<amrex::Real const>& stress_xx,
               const amrex::Array4<amrex::Real const>& stress_yy,
               const amrex::Array4<amrex::Real const>& stress_zz,
               const amrex::Array4<amrex::Real const>& shear_stress_12,
               const amrex::Array4<amrex::Real const>& stress13_mf,
               const amrex::Array4<amrex::Real const>& stress23_mf)
{
    amrex::Real tau11_mean = stress_xx(i,j,k);
    amrex::Real tau22_mean = stress_yy(i,j,k);
    amrex::Real tau33_mean = stress_zz(i,j,k);
    amrex::Real tau12_mean = fourth * ( shear_stress_12(i  , j  , k  ) + shear_stress_12(i  , j+1, k  )
                                  + shear_stress_12(i+1, j  , k  ) + shear_stress_12(i+1, j+1, k  ) );
    amrex::Real tau13_mean = fourth * ( stress13_mf(i  , j  , k  ) + stress13_mf(i  , j  , k+1)
                                  + stress13_mf(i+1, j  , k  ) + stress13_mf(i+1, j  , k+1) );
    amrex::Real tau23_mean = fourth * ( stress23_mf(i  , j  , k  ) + stress23_mf(i  , j  , k+1)
                                  + stress23_mf(i  , j+1, k  ) + stress23_mf(i  , j+1, k+1) );

    amrex::Real StrainRateSq = tau11_mean*tau11_mean + tau22_mean*tau22_mean + tau33_mean*tau33_mean
                       + two*tau12_mean*tau12_mean + two*tau13_mean*tau13_mean + two*tau23_mean*tau23_mean;

    return StrainRateSq;
}

struct StressTensorViews {
    amrex::Array4<amrex::Real const> stress_xx, stress_yy, stress_zz, shear_stress_12, stress13_mf, stress23_mf;
};

inline StressTensorViews
stress_tensor_arrays (amrex::Vector<std::unique_ptr<amrex::MultiFab>>& Stress_lev, const amrex::MFIter& mfi)
{
    return { Stress_lev[StressIndex::stress_xx]->const_array(mfi), Stress_lev[StressIndex::stress_yy]->const_array(mfi),
             Stress_lev[StressIndex::stress_zz]->const_array(mfi), Stress_lev[StressIndex::shear_stress_12]->const_array(mfi),
             Stress_lev[StressIndex::stress13_mf]->const_array(mfi), Stress_lev[StressIndex::stress23_mf]->const_array(mfi) };
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeStrainRateSq_EB (int& i, int& j, int& k,
               const amrex::Array4<amrex::Real const>& stress_xx,
               const amrex::Array4<amrex::Real const>& stress_yy,
               const amrex::Array4<amrex::Real const>& stress_zz,
               const amrex::Array4<amrex::Real const>& shear_stress_12,
               const amrex::Array4<amrex::Real const>& stress13_mf,
               const amrex::Array4<amrex::Real const>& stress23_mf,
               const amrex::Array4<const amrex::EBCellFlag>& center_flag_arr,
               const amrex::Array4<const amrex::EBCellFlag>& u_cell_flags,
               const amrex::Array4<const amrex::EBCellFlag>& v_cell_flags,
               const amrex::Array4<const amrex::EBCellFlag>& w_cell_flags)
{
    amrex::Real StrainRateSq = zero;
    if (!center_flag_arr(i,j,k).isCovered()) {
        amrex::Real tau11_mean = stress_xx(i,j,k);
        amrex::Real tau22_mean = stress_yy(i,j,k);
        amrex::Real tau33_mean = stress_zz(i,j,k);
        amrex::Real tau12_mean = zero;
        amrex::Real tau13_mean = zero;
        amrex::Real tau23_mean = zero;

        amrex::Real s12_sample_count = zero;
        if (!u_cell_flags(i,j,k).isCovered() || !v_cell_flags(i,j,k).isCovered()) {
            tau12_mean += shear_stress_12(i,j,k);
            s12_sample_count += one;
        }
        if (!u_cell_flags(i+1,j,k).isCovered() || !v_cell_flags(i,j,k).isCovered()) {
            tau12_mean += shear_stress_12(i+1,j,k);
            s12_sample_count += one;
        }
        if (!u_cell_flags(i,j,k).isCovered() || !v_cell_flags(i,j+1,k).isCovered()) {
            tau12_mean += shear_stress_12(i,j+1,k);
            s12_sample_count += one;
        }
        if (!u_cell_flags(i+1,j,k).isCovered() || !v_cell_flags(i,j+1,k).isCovered()) {
            tau12_mean += shear_stress_12(i+1,j+1,k);
            s12_sample_count += one;
        }
        if (s12_sample_count > zero) {
            tau12_mean /= s12_sample_count;
        }

        amrex::Real s13_sample_count = zero;
        if (!u_cell_flags(i,j,k).isCovered() || !w_cell_flags(i,j,k).isCovered()) {
            tau13_mean += stress13_mf(i, j, k);
            s13_sample_count += one;
        }
        if (!u_cell_flags(i,j,k).isCovered() || !w_cell_flags(i,j,k+1).isCovered()) {
            tau13_mean += stress13_mf(i, j, k+1);
            s13_sample_count += one;
        }
        if (!u_cell_flags(i+1,j,k).isCovered() || !w_cell_flags(i,j,k).isCovered()) {
            tau13_mean += stress13_mf(i+1, j, k);
            s13_sample_count += one;
        }
        if (!u_cell_flags(i+1,j,k).isCovered() || !w_cell_flags(i,j,k+1).isCovered()) {
            tau13_mean += stress13_mf(i+1, j, k+1);
            s13_sample_count += one;
        }
        if (s13_sample_count > zero) {
            tau13_mean /= s13_sample_count;
        }

        amrex::Real s23_sample_count = zero;
        if (!v_cell_flags(i,j,k).isCovered() || !w_cell_flags(i,j,k).isCovered()) {
            tau23_mean += stress23_mf(i, j, k);
            s23_sample_count += one;
        }
        if (!v_cell_flags(i,j,k).isCovered() || !w_cell_flags(i,j,k+1).isCovered()) {
            tau23_mean += stress23_mf(i, j, k+1);
            s23_sample_count += one;
        }
        if (!v_cell_flags(i,j+1,k).isCovered() || !w_cell_flags(i,j,k).isCovered()) {
            tau23_mean += stress23_mf(i, j+1, k);
            s23_sample_count += one;
        }
        if (!v_cell_flags(i,j+1,k).isCovered() || !w_cell_flags(i,j,k+1).isCovered()) {
            tau23_mean += stress23_mf(i, j+1, k+1);
            s23_sample_count += one;
        }
        if (s23_sample_count > zero) {
            tau23_mean /= s23_sample_count;
        }

        StrainRateSq = tau11_mean*tau11_mean + tau22_mean*tau22_mean + tau33_mean*tau33_mean
               + two*tau12_mean*tau12_mean + two*tau13_mean*tau13_mean + two*tau23_mean*tau23_mean;
    }

    return StrainRateSq;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeStrainRateSq2D (int& i, int& j, int& k,
                 const amrex::Array4<amrex::Real const>& stress_xx,
                 const amrex::Array4<amrex::Real const>& stress_yy,
                 const amrex::Array4<amrex::Real const>& shear_stress_12)
{
    amrex::Real stress_diff = stress_xx(i,j,k) - stress_yy(i,j,k);
    amrex::Real tau12_mean = fourth * ( shear_stress_12(i  , j  , k  ) + shear_stress_12(i  , j+1, k  )
                                  + shear_stress_12(i+1, j  , k  ) + shear_stress_12(i+1, j+1, k  ) );
    return half_value * stress_diff*stress_diff + two*tau12_mean*tau12_mean;
}
#endif
