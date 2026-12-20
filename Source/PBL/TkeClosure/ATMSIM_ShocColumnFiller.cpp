#include "ATMSIM_ShocColumnFiller.H"

#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_MoistUtils.H"
#include "ATMSIM_ShocThermoUtils.H"

using namespace amrex;

namespace
{
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real species_q (const Array4<const Real>& cell_state_arr,
             int i, int j, int k,
             int comp, Real rho, int ncomp)
{
    return closure_valid_comp(comp, ncomp) ? cell_state_arr(i,j,k,comp) / rho : Real(0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real four_node_height_avg (const Array4<const Real>& z, int i, int j, int k) noexcept
{
    return 0.25_rt * (z(i  ,j  ,k) +
                      z(i+1,j  ,k) +
                      z(i  ,j+1,k) +
                      z(i+1,j+1,k));
}
}

void
ShocColumnFiller::load_column_inputs (ShocColumnFields& col,
                              const MFIter& mfi,
                              const MultiFab& cons,
                              const MultiFab& xvel,
                              const MultiFab& yvel,
                              const MultiFab& zvel,
                              const MultiFab* heat_flux_zface,
                              const MultiFab* vap_flux3,
                              const MultiFab* stress13_mf,
                              const MultiFab* stress23_mf,
                              const MultiFab& z_phys_nd,
                              const Geometry& geom,
                              const MoistureSlots& humid_indices)
{
    const auto& cell_state_arr = cons.const_array(mfi);
    const auto& u_comp_view = xvel.const_array(mfi);
    const auto& v_comp_view = yvel.const_array(mfi);
    const auto& w_comp_view = zvel.const_array(mfi);
    const auto& z_field_view = z_phys_nd.const_array(mfi);

    const Array4<const Real> sensible_flux_arr = heat_flux_zface ? heat_flux_zface->const_array(mfi) : Array4<const Real>{};
    const Array4<const Real> vap_flux_view = vap_flux3 ? vap_flux3->const_array(mfi) : Array4<const Real>{};
    const Array4<const Real> stress13_view = stress13_mf ? stress13_mf->const_array(mfi) : Array4<const Real>{};
    const Array4<const Real> stress23_view = stress23_mf ? stress23_mf->const_array(mfi) : Array4<const Real>{};

    auto full_z_arr = col.zt.array();
    auto half_z_arr = col.zi.array();
    auto cell_dz_arr = col.dz.array();
    auto p_center_arr = col.mid_pressure.array();
    auto p_iface_arr = col.p_int.array();
    auto rho_fab_view = col.rho.array();
    auto pot_temp_arr = col.pottemp.array();
    auto exner_fn_arr = col.pressure_ratio_pow.array();
    auto virt_pot_temp_arr = col.theta_virtual.array();
    auto liq_pot_temp_arr = col.liq_pot_temp.array();
    auto vapor_arr = col.qv.array();
    auto cond_water_view = col.qc.array();
    auto ice_mixratio_arr = col.qi.array();
    auto qtot_arr = col.qw.array();
    auto shoc_condensate_arr = col.shoc_condensate.array();
    auto abs_temp_arr = col.tabs.array();
    auto turb_energy_arr = col.tke.array();
    auto column_u_arr = col.u.array();
    auto column_v_arr = col.v.array();
    auto column_w_arr = col.w.array();
    auto dry_static_arr = col.dry_static_energy.array();
    auto sfc_buoy_flux_arr = col.surf_sensible_flux.array();
    auto wflux_lat_arr = col.surf_latent_flux.array();
    auto sfc_stress_u_arr = col.surf_stress_u.array();
    auto sfc_stress_v_arr = col.surf_stress_v.array();

    const auto problo = geom.ProbLoArray();
    const auto dx = geom.CellSizeArray();
    const int klo = col.layout.kmin;
    const int khi = col.layout.kmax;
    const int ncomp = cons.nComp();
    const auto layout = col.layout;
    amrex::ignore_unused(problo, dx);
    const Box plane_box = amrex::makeSlab(mfi.validbox(), 2, klo);

    ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        const int ic = closure_column_index(layout, i, j);
        const Real rho_sfc_cell = amrex::max(cell_state_arr(i,j,klo,ConsDensity_comp), 1.0e-12_rt);

        if (heat_flux_zface) sfc_buoy_flux_arr(ic,0,0) = sensible_flux_arr(i,j,klo) / rho_sfc_cell;
        if (vap_flux3) wflux_lat_arr(ic,0,0) = vap_flux_view(i,j,klo) / rho_sfc_cell;
        if (stress13_mf) {
            sfc_stress_u_arr(ic,0,0) = 0.5_rt * (stress13_view(i,j,klo) + stress13_view(i+1,j,klo)) / rho_sfc_cell;
        }
        if (stress23_mf) {
            sfc_stress_v_arr(ic,0,0) = 0.5_rt * (stress23_view(i,j,klo) + stress23_view(i,j+1,klo)) / rho_sfc_cell;
        }

        for (int k = klo; k <= khi; ++k) {
            const int kk = k - klo;
            const Real zlo = four_node_height_avg(z_field_view, i, j, k);
            const Real zhi = four_node_height_avg(z_field_view, i, j, k+1);
            const Real zc = 0.5_rt * (zlo + zhi);
            const Real dz = zhi - zlo;
            const Real rho = cell_state_arr(i,j,k,ConsDensity_comp);
            const Real pottemp = cell_state_arr(i,j,k,RhoPotTemp_comp) / rho;
            const Real qv = species_q(cell_state_arr, i, j, k, humid_indices.qv, rho, ncomp);
            const Real qc = species_q(cell_state_arr, i, j, k, humid_indices.qc, rho, ncomp);
            const Real qi = species_q(cell_state_arr, i, j, k, humid_indices.qi, rho, ncomp);
            const Real p = getPressureFromRhoTheta(cell_state_arr(i,j,k,RhoPotTemp_comp), qv);
            const Real tabs = getTempFromRhoRhoTheta(rho, cell_state_arr(i,j,k,RhoPotTemp_comp), qv);
            const Real condensate_total = qc + qi;
            const Real pressure_ratio_pow = tabs / amrex::max(pottemp, 1.0e-12_rt);
            const Real liq_pot_temp = sgs_pbl::liquid_potential_temp(pottemp, qc, qi, pressure_ratio_pow);
            const Real theta_virtual = pottemp * (1.0_rt + 0.61_rt * qv - condensate_total);
            const Real qke = cell_state_arr(i,j,k,RhoTurbEnergy_comp) / rho;

            full_z_arr(ic,kk,0) = zc;
            half_z_arr(ic,kk,0) = zlo;
            half_z_arr(ic,kk+1,0) = zhi;
            cell_dz_arr(ic,kk,0) = dz;
            p_center_arr(ic,kk,0) = p;
            rho_fab_view(ic,kk,0) = rho;
            pot_temp_arr(ic,kk,0) = pottemp;
            exner_fn_arr(ic,kk,0) = pressure_ratio_pow;
            virt_pot_temp_arr(ic,kk,0) = theta_virtual;
            liq_pot_temp_arr(ic,kk,0) = liq_pot_temp;
            vapor_arr(ic,kk,0) = qv;
            cond_water_view(ic,kk,0) = qc;
            ice_mixratio_arr(ic,kk,0) = qi;
            qtot_arr(ic,kk,0) = qv + qc + qi;
            shoc_condensate_arr(ic,kk,0) = condensate_total;
            abs_temp_arr(ic,kk,0) = tabs;
            turb_energy_arr(ic,kk,0) = qke;
            dry_static_arr(ic,kk,0) = dry_spheat * tabs + GRAVITY_ACCEL * zc;

            column_u_arr(ic,kk,0) = 0.5_rt * (u_comp_view(i,j,k) + u_comp_view(i+1,j,k));
            column_v_arr(ic,kk,0) = 0.5_rt * (v_comp_view(i,j,k) + v_comp_view(i,j+1,k));
            column_w_arr(ic,kk,0) = 0.5_rt * (w_comp_view(i,j,k) + w_comp_view(i,j,k+1));
        }

        p_iface_arr(ic,0,0) = p_center_arr(ic,0,0);
        for (int k = klo+1; k <= khi; ++k) {
            const int kk = k - klo;
            p_iface_arr(ic,kk,0) = 0.5_rt * (p_center_arr(ic,kk-1,0) + p_center_arr(ic,kk,0));
        }
        p_iface_arr(ic,layout.nlev,0) = p_center_arr(ic,layout.nlev-1,0);
    });
}
