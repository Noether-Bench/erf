#ifndef ATMSIM_TURB_KIN_ENERGY_SOURCES_H_
#define ATMSIM_TURB_KIN_ENERGY_SOURCES_H_

#include <AMReX.H>
#include <AMReX_BCRec.H>

#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_NumConst.H"
#include "AtmSim_SurfaceFluxLayer.H"
#include "ATMSIM_PBLModels.H"

template <typename BoundaryLayerDzInvFunctor>
void
AddTurbKinEnergySources (const amrex::Box& bx, const amrex::Box& domain,
                  const amrex::Array4<const amrex::Real>& u,
                  const amrex::Array4<const amrex::Real>& v,
                  const amrex::Array4<const amrex::Real>& cell_values,
                  const amrex::Array4<const amrex::Real>& cell_primitives,
                  const amrex::Array4<amrex::Real>& cell_tendency,
                  const amrex::Array4<const amrex::Real>& shear_sq_a,
                  const amrex::Array4<const amrex::Real>& heat_flux_z_arr,
                  const amrex::Array4<const amrex::Real>& moisture_flux1_z,
                  const amrex::Array4<const amrex::Real>& tke_sink,
                  const amrex::Array4<const amrex::Real>& stress13_mf,
                  const amrex::Array4<const amrex::Real>& stress23_mf,
                  const amrex::Array4<const amrex::Real>& visc_turb,
                  const SolverSettings& solveConfig,
                  const int level,
                  const amrex::Array4<const amrex::Real>& temp_mean_arr,
                  const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> gravity_device,
                  const amrex::BCRec* edge_rec_ptr,
                  const bool use_SurfaceModel,
                  const amrex::Vector<std::unique_ptr<SurfaceBoundary>>& FaceLayers,
                  const BoundaryLayerDzInvFunctor& boundary_layer_dz_inv)
{
    BL_PROFILE("AddTurbKinEnergySources()");

    const TurbulenceConfig& turbSettings = solveConfig.turbSettings[level];

    const bool l_use_k_equation      = turbSettings.use_k_equation;
    const bool l_implicit_dissipation = turbSettings.use_k_equation && turbSettings.implicit_tke_sink;
    const bool l_use_pbl_scheme      = turbSettings.use_pbl_turb_energy;

    const bool SurfaceLayer_zlo = use_SurfaceModel && FaceLayers[amrex::Orientation::zlo()] != nullptr;

    const bool use_ref_potential = (turbSettings.theta_ref_scale > 0);
    const amrex::Real inv_potential_ref = one / amrex::max(turbSettings.theta_ref_scale,
                                                       std::numeric_limits<amrex::Real>::min());
    const amrex::Real l_inv_potential0 = (use_ref_potential) ? inv_potential_ref : one;
    const amrex::Real l_grav_mag      = std::abs(gravity_device[2]);

    if (l_use_k_equation) {
        int quantity_index = RhoTurbEnergy_comp;
        AMREX_ASSERT(heat_flux_z_arr.contains(bx.smallEnd(0), bx.smallEnd(1), bx.smallEnd(2)) &&
                     heat_flux_z_arr.contains(bx.bigEnd(0),   bx.bigEnd(1),   bx.bigEnd(2)+1));
        const bool l_vapor_buoy = turbSettings.rans_buoyancy_with_moisture && (turbSettings.rans_model == ClosureType::tkeTransport);
        const int  l_vapor_index    = solveConfig.humid_indices.qv - 1;
        if (l_vapor_buoy) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(moisture_flux1_z && l_vapor_index >= 0,
                "sim.rans_buoyancy_with_moisture needs the water vap_transfer flux (a humidity_in model that carries qv)");
            AMREX_ASSERT(moisture_flux1_z.contains(bx.smallEnd(0), bx.smallEnd(1), bx.smallEnd(2)) &&
                         moisture_flux1_z.contains(bx.bigEnd(0),   bx.bigEnd(1),   bx.bigEnd(2)+1));
        }
        amrex::ParallelFor(bx,[=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real sens_flux_cc = amrex::Real(0.5) * ( heat_flux_z_arr(i,j,k) + heat_flux_z_arr(i,j,k+1) );
            amrex::Real buoy_term;
            if (l_vapor_buoy) {
                const amrex::Real qv     = cell_primitives(i,j,k,l_vapor_index);
                const amrex::Real th     = cell_primitives(i,j,k,PrimPotTemp_comp);
                const amrex::Real moist_flux_cc = amrex::Real(0.5) * ( moisture_flux1_z(i,j,k) + moisture_flux1_z(i,j,k+1) );
                buoy_term = l_grav_mag * l_inv_potential0 * ((one + virtual_temp_coef * qv) * sens_flux_cc + virtual_temp_coef * th * moist_flux_cc);
                if (!use_ref_potential) {
                    buoy_term /= th * (one + virtual_temp_coef * qv);
                }
            } else {
                buoy_term = l_grav_mag * l_inv_potential0 * sens_flux_cc;
                if (!use_ref_potential) {
                    buoy_term /= cell_primitives(i,j,k,PrimPotTemp_comp);
                }
            }
            cell_tendency(i,j,k,quantity_index) += buoy_term;

            cell_tendency(i,j,k,quantity_index) += two*visc_turb(i,j,k,EddyCoeffIds::Viscosity_v) * shear_sq_a(i,j,k);

            if (!l_implicit_dissipation) {
                cell_tendency(i,j,k,quantity_index) -= tke_sink(i,j,k);
            }
        });
    }

    if (l_use_pbl_scheme) {
        int quantity_index = RhoTurbEnergy_comp;
        auto closure_b1_local = turbSettings.pbl_mynn_prognostic.B1;

        const bool l_sfc_bottom = SurfaceLayer_zlo;
        const stability_funcs l_sim_funcs = SurfaceLayer_zlo ?
            FaceLayers[amrex::Orientation::zlo()]->stability_functions() : stability_funcs{};

        amrex::ParallelFor(bx,[=,moist_comp_ids=solveConfig.humid_indices] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            bool cons_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::state_bc].lo(2) == AtmSimBCType::ext_dir) );
            bool cons_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::state_bc].hi(2) == AtmSimBCType::ext_dir) );
            bool xvel_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].lo(2) == AtmSimBCType::ext_dir) );
            bool xvel_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::x_vel_bc].hi(2) == AtmSimBCType::ext_dir) );
            bool yvel_dirichlet_bottom = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].lo(2) == AtmSimBCType::ext_dir) );
            bool yvel_dirichlet_top = ( (edge_rec_ptr[BoundaryFieldIds::y_vel_bc].hi(2) == AtmSimBCType::ext_dir) );

            const auto cell_dz_inv = boundary_layer_dz_inv(i,j,k);

            cell_tendency(i, j, k, quantity_index) += ComputeQSquaredSourceTerms(i,j,k,u,v,cell_values,cell_primitives,
                                                                  visc_turb,domain,cell_dz_inv,
                                                                  closure_b1_local,temp_mean_arr(i,j,0),
                                                                  moist_comp_ids,
                                                                  cons_dirichlet_bottom, cons_dirichlet_top,
                                                                  xvel_dirichlet_bottom, xvel_dirichlet_top,
                                                                  yvel_dirichlet_bottom, yvel_dirichlet_top,
                                                                  stress13_mf, stress23_mf, heat_flux_z_arr, moisture_flux1_z,
                                                                  l_sfc_bottom, l_sim_funcs);
        });
    }
}

#endif
