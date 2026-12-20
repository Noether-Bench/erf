#ifndef ATMSIM_PBLMODELS_H_
#define ATMSIM_PBLMODELS_H_

#include <functional>
#include <limits>
#include <memory>

#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include "AtmSim_Constants.H"
#include "AtmSim_StateData.H"
#include "AtmSim_MOSTUtils.H"

namespace twohalf_edmf { class PblStateStore; }

void
ComputeDiffusivityTkeLocal (double dt,
                       const amrex::MultiFab& xvel,
                       const amrex::MultiFab& yvel,
                       amrex::MultiFab& state_working,
                       amrex::MultiFab& mixCoeffMf,
                       const amrex::Geometry& geom,
                       const TurbulenceConfig& turbSettings,
                       std::unique_ptr<SurfaceBoundary>& FaceLayers,
                       bool on_fitted_terrain,
                       bool moisture_active,
                       int level,
                       const amrex::BCRec* edge_rec_ptr,
                       bool  ,
                       const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                       const std::unique_ptr<amrex::MultiFab>& z_surface_node,
                       const std::unique_ptr<amrex::MultiFab>& z_phys_center,
                       const MoistureSlots& humid_indices);

void
ComputeDiffusivityTkeStabFn (const amrex::MultiFab& xvel,
                          const amrex::MultiFab& yvel,
                          const amrex::MultiFab& state_working,
                          amrex::MultiFab& mixCoeffMf,
                          const amrex::Geometry& geom,
                          const TurbulenceConfig& turbSettings,
                          std::unique_ptr<SurfaceBoundary>& FaceLayers,
                          bool on_fitted_terrain,
                          bool moisture_active,
                          int level,
                          const amrex::BCRec* edge_rec_ptr,
                          bool  ,
                          const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                          const std::unique_ptr<amrex::MultiFab>& z_surface_node,
                          const std::unique_ptr<amrex::MultiFab>& z_phys_center,
                          const MoistureSlots& humid_indices);

void
ComputeDiffusivityTkeMassFlux (amrex::Real dt,
                            const amrex::MultiFab& xvel,
                            const amrex::MultiFab& yvel,
                            const amrex::MultiFab& state_working,
                            amrex::MultiFab& mixCoeffMf,
                            const amrex::Geometry& geom,
                            const TurbulenceConfig& turbSettings,
                            std::unique_ptr<SurfaceBoundary>& FaceLayers,
                            bool on_fitted_terrain,
                            bool moisture_active,
                            int level,
                            const amrex::BCRec* edge_rec_ptr,
                            bool  ,
                            const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                            const std::unique_ptr<amrex::MultiFab>& z_surface_node,
                            const std::unique_ptr<amrex::MultiFab>& z_phys_center,
                            const MoistureSlots& humid_indices,
                            const amrex::MultiFab* heat_rate_mf,
                            twohalf_edmf::PblStateStore* edmf_state);

void
ApplyMYNNEDMFSources (amrex::Real dt,
                         amrex::MultiFab& cons,
                         amrex::MultiFab& xvel,
                         amrex::MultiFab& yvel,
                         const amrex::MultiFab& zvel,
                         const amrex::Geometry& geom,
                         SurfaceBoundary& FaceLayers,
                         bool moisture_active,
                         int level,
                         const amrex::MultiFab* z_phys_nd,
                         const MoistureSlots& humid_indices,
                         const amrex::MultiFab* heat_rate_mf,
                         twohalf_edmf::PblStateStore& edmf_state);

void
ComputeDiffusivityKProfile (const amrex::MultiFab& xvel,
                       const amrex::MultiFab& yvel,
                       const amrex::MultiFab& state_working,
                       amrex::MultiFab& mixCoeffMf,
                       const amrex::Geometry& geom,
                       const TurbulenceConfig& turbSettings,
                       std::unique_ptr<SurfaceBoundary>& FaceLayers,
                       bool on_fitted_terrain,
                       bool moisture_active,
                       int level,
                       const amrex::BCRec* edge_rec_ptr,
                       bool  ,
                       const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                       const std::unique_ptr<amrex::MultiFab>& z_surface_node,
                       const std::unique_ptr<amrex::MultiFab>& z_phys_center,
                       const MoistureSlots& humid_indices,
                       const amrex::MultiFab* terrain_mask_mf = nullptr,
                       const amrex::MultiFab* Fire_heat_atm = nullptr,
                       amrex::GpuArray<const amrex::MultiFab*, 2> mf_m = {{nullptr, nullptr}});

void
ComputeDiffusivityNonlocalK (const amrex::MultiFab& xvel,
                       const amrex::MultiFab& yvel,
                       const amrex::MultiFab& state_working,
                       amrex::MultiFab& mixCoeffMf,
                       const amrex::Geometry& geom,
                       const TurbulenceConfig& turbSettings,
                       std::unique_ptr<SurfaceBoundary>& FaceLayers,
                       bool on_fitted_terrain,
                       bool moisture_active,
                       int level,
                       const amrex::BCRec* edge_rec_ptr,
                       bool  ,
                       const std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                       const std::unique_ptr<amrex::MultiFab>& z_surface_node,
                       const std::unique_ptr<amrex::MultiFab>& z_phys_center,
                       const MoistureSlots& humid_indices,
                       const amrex::MultiFab* heat_rate_mf = nullptr,
                       const amrex::MultiFab* terrain_mask_mf = nullptr,
                       amrex::GpuArray<const amrex::MultiFab*, 2> mf_m = {{nullptr, nullptr}});

struct PBLRecipSpacing
{
    amrex::Real interior;
    amrex::Real dirichlet_lo;
    amrex::Real dirichlet_hi;
};

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
FetchStratValue (int i, int j, int k,
                const BuoyancyTempKind strat_choice,
                const amrex::Array4<const amrex::Real>& cell_values,
                const MoistureSlots& humid_indices)
{
    if (strat_choice == BuoyancyTempKind::pottemp) {
        return cell_values(i,j,k,RhoPotTemp_comp) / cell_values(i,j,k,ConsDensity_comp);
    } else if (strat_choice == BuoyancyTempKind::liq_pot_temp) {
        return GetLiquidWaterPotTemp(i,j,k,cell_values,humid_indices);
    }
    return CellVirtualTheta(i,j,k,cell_values,humid_indices);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void
ColumnVerticalGradients (int i, int j, int k,
                               const amrex::Array4<const amrex::Real>& ucomp_fab,
                               const amrex::Array4<const amrex::Real>& vcomp_fab,
                               const amrex::Array4<const amrex::Real>& cell_values,
                               const int dom_k_min,
                               const int dom_k_max,
                               const PBLRecipSpacing& inv_stretched_dz,
                               const bool cons_dirichlet_bottom,
                               const bool cons_dirichlet_top,
                               const bool xvel_dirichlet_bottom,
                               const bool xvel_dirichlet_top,
                               const bool yvel_dirichlet_bottom,
                               const bool yvel_dirichlet_top,
                               amrex::Real& vert_grad_theta,
                               amrex::Real& dudz,
                               amrex::Real& dvdz,
                               const MoistureSlots& humid_indices,
                               const BuoyancyTempKind strat_choice = BuoyancyTempKind::virt_pot_temp)
{
    if ( k==dom_k_max && cons_dirichlet_top ) {
        vert_grad_theta = ( FetchStratValue(i,j,k+1,strat_choice,cell_values,humid_indices)
                    -FetchStratValue(i,j,k  ,strat_choice,cell_values,humid_indices) )*inv_stretched_dz.dirichlet_hi;
    } else if ( k==dom_k_min && cons_dirichlet_bottom ) {
        vert_grad_theta = ( FetchStratValue(i,j,k  ,strat_choice,cell_values,humid_indices)
                    -FetchStratValue(i,j,k-1,strat_choice,cell_values,humid_indices) )*inv_stretched_dz.dirichlet_lo;
    } else {
        vert_grad_theta = ( FetchStratValue(i,j,k+1,strat_choice,cell_values,humid_indices)
                    -FetchStratValue(i,j,k-1,strat_choice,cell_values,humid_indices) )*inv_stretched_dz.interior;
    }

    if ( k==dom_k_max && xvel_dirichlet_top ) {
        dudz = half_value*( ucomp_fab(i  ,j,k+1) - ucomp_fab(i  ,j,k)
                       +ucomp_fab(i+1,j,k+1) - ucomp_fab(i+1,j,k) )*inv_stretched_dz.dirichlet_hi;
    } else if ( k==dom_k_min && xvel_dirichlet_bottom ) {
        dudz = half_value*( ucomp_fab(i  ,j,k) - ucomp_fab(i  ,j,k-1)
                       +ucomp_fab(i+1,j,k) - ucomp_fab(i+1,j,k-1) )*inv_stretched_dz.dirichlet_lo;
    } else {
        dudz = half_value*( ucomp_fab(i  ,j,k+1) - ucomp_fab(i  ,j,k-1)
                       +ucomp_fab(i+1,j,k+1) - ucomp_fab(i+1,j,k-1) )*inv_stretched_dz.interior;
    }

    if ( k==dom_k_max && yvel_dirichlet_top ) {
        dvdz = half_value*( vcomp_fab(i,j  ,k+1) - vcomp_fab(i,j  ,k)
                       +vcomp_fab(i,j+1,k+1) - vcomp_fab(i,j+1,k) )*inv_stretched_dz.dirichlet_hi;
    } else if ( k==dom_k_min && yvel_dirichlet_bottom ) {
        dvdz = half_value*( vcomp_fab(i,j  ,k) - vcomp_fab(i,j  ,k-1)
                       +vcomp_fab(i,j+1,k) - vcomp_fab(i,j+1,k-1) )*inv_stretched_dz.dirichlet_lo;
    } else {
        dvdz = half_value*( vcomp_fab(i,j  ,k+1) - vcomp_fab(i,j  ,k-1)
                       +vcomp_fab(i,j+1,k+1) - vcomp_fab(i,j+1,k-1) )*inv_stretched_dz.interior;
    }
}

struct PBLSimilarityInputs
{
    amrex::Real u_scale  {zero};
    amrex::Real virt_temp_scale {zero};
    amrex::Real k_frac    {zero};
    amrex::Real zeta    {zero};
    stability_funcs stab_fns{};
};

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeVirtualTempScalePBL (amrex::Real tstar_mf,
                        amrex::Real moisture_scale,
                        amrex::Real pottemp,
                        amrex::Real qv,
                        bool moisture_active)
{
    amrex::Real virt_temp_scale = tstar_mf * (one + virtual_temp_coef*qv);
    if (moisture_active) { virt_temp_scale += virtual_temp_coef * pottemp * moisture_scale; }
    return virt_temp_scale;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void
AdjustGradientsForSurfaceLayer (const PBLSimilarityInputs& sl,
                               amrex::Real& vert_grad_theta,
                               amrex::Real& dudz,
                               amrex::Real& dvdz)
{
    const stability_funcs& stab_fns = sl.stab_fns;
    const amrex::Real recip_karman_z = one / (VON_KARMAN * sl.k_frac);
    dudz     = sl.u_scale  * stab_fns.calc_mom_gradient(sl.zeta) * recip_karman_z;
    dvdz     = zero;
    vert_grad_theta = sl.virt_temp_scale * stab_fns.calc_heat_gradient(sl.zeta) * recip_karman_z;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeQSquaredSourceTerms (int i, int j, int k,
                       const amrex::Array4<const amrex::Real>& ucomp_fab,
                       const amrex::Array4<const amrex::Real>& vcomp_fab,
                       const amrex::Array4<const amrex::Real>& cell_values,
                       const amrex::Array4<const amrex::Real>& cell_primitives,
                       const amrex::Array4<const amrex::Real>& eddy_k_arr,
                       const amrex::Box& domain,
                       const PBLRecipSpacing inv_stretched_dz,
                       amrex::Real closure_b1_local,
                       const amrex::Real pot_temp_mean,
                       const MoistureSlots& humid_indices,
                       bool cons_dirichlet_bottom,
                       bool cons_dirichlet_top,
                       bool xvel_dirichlet_bottom,
                       bool xvel_dirichlet_top,
                       bool yvel_dirichlet_bottom,
                       bool yvel_dirichlet_top,
                       const amrex::Array4<const amrex::Real>& stress13_mf,
                       const amrex::Array4<const amrex::Real>& stress23_mf,
                       const amrex::Array4<const amrex::Real>& heat_flux_z_arr,
                       const amrex::Array4<const amrex::Real>& moisture_flux1_z,
                       bool has_sfc_layer_zlo,
                       const stability_funcs& stab_fns)
{
    amrex::Real qke_source_sum = zero;

    int dom_k_min = domain.smallEnd(2);
    int dom_k_max = domain.bigEnd(2);

    const amrex::Real rho = cell_values(i,j,k,ConsDensity_comp);


    const bool has_sfc_fluxes = ( has_sfc_layer_zlo && (k == dom_k_min) &&
                                      stress13_mf && stress23_mf && heat_flux_z_arr );

    if (has_sfc_fluxes)
    {

        const amrex::Real pottemp = cell_values(i,j,k,RhoPotTemp_comp) / rho;
        const amrex::Real qv    = (humid_indices.qv >= 0) ?
                                  cell_values(i,j,k,humid_indices.qv) / rho : zero;


        const amrex::Real tau_xz_sfc = half_value * ( stress13_mf(i,j,k) + stress13_mf(i+1,j,k) );
        const amrex::Real tau_yz_sfc = half_value * ( stress23_mf(i,j,k) + stress23_mf(i,j+1,k) );
        const amrex::Real sfc_stress_mag = std::sqrt(tau_xz_sfc*tau_xz_sfc + tau_yz_sfc*tau_yz_sfc);
        const amrex::Real ustar_squared = sfc_stress_mag / rho;
        const amrex::Real ustar  = std::sqrt(ustar_squared);

        amrex::Real virt_hflux_sfc = heat_flux_z_arr(i,j,k) * (one + virtual_temp_coef*qv);
        if (moisture_flux1_z) { virt_hflux_sfc += virtual_temp_coef * pottemp * moisture_flux1_z(i,j,k); }

        const amrex::Real z1 = one / inv_stretched_dz.dirichlet_lo;

        const amrex::Real virt_pot_temp = pottemp * (one + virtual_temp_coef*qv);
        const amrex::Real eps    = std::numeric_limits<amrex::Real>::epsilon();
        amrex::Real zeta = zero;
        if (std::abs(virt_hflux_sfc) > eps && ustar > eps) {
            const amrex::Real mo_length_raw = -( virt_pot_temp * rho * ustar_squared * ustar )
                                        / ( VON_KARMAN * GRAVITY_ACCEL * virt_hflux_sfc );
            zeta = z1 / mo_length_raw;
        }

        const amrex::Real wind_shear_fn = stab_fns.calc_mom_gradient(zeta);


        const amrex::Real tau_xz_center = fourth * ( stress13_mf(i,j,k  ) + stress13_mf(i+1,j,k  )
                                           + stress13_mf(i,j,k+1) + stress13_mf(i+1,j,k+1) );
        const amrex::Real tau_yz_center = fourth * ( stress23_mf(i,j  ,k) + stress23_mf(i,j  ,k+1)
                                           + stress23_mf(i,j+1,k) + stress23_mf(i,j+1,k+1) );

        amrex::Real virt_hflux_center = half_value * ( heat_flux_z_arr(i,j,k) + heat_flux_z_arr(i,j,k+1) ) * (one + virtual_temp_coef*qv);
        if (moisture_flux1_z) {
            virt_hflux_center += virtual_temp_coef * pottemp * half_value * ( moisture_flux1_z(i,j,k) + moisture_flux1_z(i,j,k+1) );
        }

        if (sfc_stress_mag > eps) {
            const amrex::Real stress_projection = (tau_xz_center*tau_xz_sfc + tau_yz_center*tau_yz_sfc) / sfc_stress_mag;
            qke_source_sum += std::max(stress_projection,amrex::Real(0.)) * ustar * wind_shear_fn / (VON_KARMAN * z1);
        }

        qke_source_sum += (GRAVITY_ACCEL/pot_temp_mean) * virt_hflux_center;
    }
    else
    {
        amrex::Real vert_grad_theta, dudz, dvdz;
        ColumnVerticalGradients(i, j, k,
                                      ucomp_fab, vcomp_fab, cell_values, dom_k_min, dom_k_max, inv_stretched_dz,
                                      cons_dirichlet_bottom, cons_dirichlet_top,
                                      xvel_dirichlet_bottom, xvel_dirichlet_top,
                                      yvel_dirichlet_bottom, yvel_dirichlet_top,
                                      vert_grad_theta, dudz, dvdz,
                                      humid_indices);


        qke_source_sum += eddy_k_arr(i,j,k,EddyCoeffIds::Viscosity_v) * (dudz*dudz + dvdz*dvdz);

        qke_source_sum -= (GRAVITY_ACCEL/pot_temp_mean)*eddy_k_arr(i,j,k,EddyCoeffIds::PotTemp_v)*vert_grad_theta;
    }

    amrex::Real qke = two * cell_primitives(i,j,k,PrimTurbEnergy_comp);
    if (std::abs(qke) > zero) {
        qke_source_sum -= rho * std::pow(qke,amrex::Real(1.5)) /
                       (closure_b1_local * eddy_k_arr(i,j,k,EddyCoeffIds::MixingLength));
    }

    return qke_source_sum;
}

struct PBLRecipSpacing_N
{
    amrex::Real value;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PBLRecipSpacing operator() (int, int, int) const noexcept
    {
        return {half_value*value, two*value, two*value};
    }
};

struct PBLRecipSpacing_S
{
    const amrex::Real* dz;
    int klo;
    int khi;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PBLRecipSpacing operator() (int, int, int k) const noexcept
    {
        const amrex::Real lower_spacing = dz[(k > klo) ? k-1 : k];
        const amrex::Real upper_spacing = dz[(k < khi) ? k+1 : k];
        return {two / (lower_spacing + two*dz[k] + upper_spacing),
                two / dz[k],
                two / dz[k]};
    }
};

struct PBLRecipSpacing_T
{
    amrex::Array4<const amrex::Real> z_cc_field;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PBLRecipSpacing operator() (int i, int j, int k) const noexcept
    {
        return {one / (z_cc_field(i,j,k+1) - z_cc_field(i,j,k-1)),
                two / (z_cc_field(i,j,k  ) - z_cc_field(i,j,k-1)),
                two / (z_cc_field(i,j,k+1) - z_cc_field(i,j,k  ))};
    }
};

inline void
SmoothBlTopField (amrex::FArrayBox& bl_depth_fab,
                    const amrex::Box& plane_valid_box,
                    const amrex::Real weight,
                    const int passes,
                    const amrex::Box& domain,
                    const amrex::Periodicity& periodicity)
{
    if (passes <= 0) { return; }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        bl_depth_fab.box().contains(amrex::grow(plane_valid_box, amrex::IntVect(passes,passes,0))),
        "SmoothBlTopField: the BL_HEIGHT work array needs `passes` columns of halo "
        "around the region being smoothed");

    amrex::FArrayBox bl_depth_scratch(bl_depth_fab.box(), 1, amrex::The_Async_Arena());
    auto bl_height = bl_depth_fab.array();
    auto bl_depth_scratch_arr = bl_depth_scratch.array();

    const auto& dom_lo = amrex::lbound(domain);
    const auto& dom_hi = amrex::ubound(domain);

    const bool wrap_along_x = periodicity.isPeriodic(0);
    const bool wrap_along_y = periodicity.isPeriodic(1);

    const amrex::Real side_weight = (one - weight) / four;

    for (int pass = 0; pass < passes; ++pass) {
        const int halo = passes - 1 - pass;
        const amrex::Box bx = amrex::grow(plane_valid_box, amrex::IntVect(halo,halo,0));

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
        {
            const int i_prev_x = (wrap_along_x || i > dom_lo.x) ? (i - 1) : i;
            const int i_next_x = (wrap_along_x || i < dom_hi.x) ? (i + 1) : i;
            const int j_prev_y = (wrap_along_y || j > dom_lo.y) ? (j - 1) : j;
            const int j_next_y = (wrap_along_y || j < dom_hi.y) ? (j + 1) : j;

            bl_depth_scratch_arr(i, j, 0) = weight * bl_height(i, j, 0)
                              + side_weight * (bl_height(i_prev_x, j, 0) + bl_height(i_next_x, j, 0) +
                                          bl_height(i, j_prev_y, 0) + bl_height(i, j_next_y, 0));
        });

        bl_depth_fab.copy<amrex::RunOn::Device>(bl_depth_scratch, bx, 0, bx, 0, 1);
    }
}


inline std::unique_ptr<amrex::MultiFab>
ExpandGhostHalo (const amrex::MultiFab& src, const int ng,
              const std::function<void(amrex::MultiFab&)>& fill)
{
    const amrex::IntVect ng_src = src.nGrowVect();
    const amrex::IntVect ng_dst(ng, ng, ng_src[2]);
    const int ncomp = src.nComp();

    constexpr amrex::Real unset = std::numeric_limits<amrex::Real>::max();

    auto dst = std::make_unique<amrex::MultiFab>(src.boxArray(), src.DistributionMap(),
                                                 ncomp, ng_dst);
    dst->setVal(unset);
    amrex::MultiFab::Copy(*dst, src, 0, 0, ncomp, ng_src);
    fill(*dst);

    for (amrex::MFIter mfi(*dst); mfi.isValid(); ++mfi) {
        const amrex::Box have = amrex::grow(mfi.validbox(), ng_src);
        const auto lo = amrex::lbound(have);
        const auto hi = amrex::ubound(have);
        auto a = dst->array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (have.contains(i, j, k)) { return; }
            const int ic = amrex::min(amrex::max(i, lo.x), hi.x);
            const int jc = amrex::min(amrex::max(j, lo.y), hi.y);
            for (int n = 0; n < ncomp; ++n) {
                if (a(i, j, k, n) == unset) { a(i, j, k, n) = a(ic, jc, k, n); }
            }
        });
    }
    return dst;
}

#endif
