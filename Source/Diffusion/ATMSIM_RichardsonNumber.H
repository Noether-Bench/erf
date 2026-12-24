
#ifndef ATMSIM_RICHARDSON_NUMBER_H_
#define ATMSIM_RICHARDSON_NUMBER_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <cmath>
#include "AtmSim_Constants.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_StateData.H"
#include "AtmSim_MoistUtils.H"

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
bool
HasCloudCondensate (int i, int j, int k,
             const amrex::Array4<const amrex::Real>& cell_values,
             int cloud_idx)
{
    if (cloud_idx >= 0) {
        amrex::Real rho = cell_values(i, j, k, ConsDensity_comp);
        amrex::Real qc = cell_values(i, j, k, cloud_idx) / rho;
        return (qc > amrex::Real(1.0e-8));
    }
    return false;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeBuoyFreq (int i, int j, int k,
           amrex::Real invSpacingZ,
           amrex::Real gravity_strength,
           const amrex::Array4<const amrex::Real>& cell_values,
           const MoistureSlots& humid_indices)
{
    const int density_comp       = ConsDensity_comp;
    const int rhoPotTemp_comp  = RhoPotTemp_comp;
    const int vap_idx_rich = humid_indices.qv;
    const int cloud_idx = humid_indices.qc;

    amrex::Real rho = cell_values(i, j, k, density_comp);

    bool reached_saturation = HasCloudCondensate(i, j, k, cell_values, cloud_idx);

    amrex::Real inv_pot_temp;
    amrex::Real theta_grad_z;

    if (reached_saturation && cloud_idx >= 0) {
        amrex::Real theta_l    = GetLiquidWaterPotTemp(i, j, k  , cell_values, humid_indices);
        amrex::Real liq_pot_temp_above= GetLiquidWaterPotTemp(i, j, k+1, cell_values, humid_indices);
        amrex::Real liq_pot_temp_below= GetLiquidWaterPotTemp(i, j, k-1, cell_values, humid_indices);

        inv_pot_temp = one / theta_l;
        theta_grad_z = half_value * (liq_pot_temp_above - liq_pot_temp_below) * invSpacingZ;

    } else if (vap_idx_rich >= 0) {
        amrex::Real theta_virtual    = CellVirtualTheta(i, j, k  , cell_values, humid_indices);
        amrex::Real virt_pot_temp_above= CellVirtualTheta(i, j, k+1, cell_values, humid_indices);
        amrex::Real virt_pot_temp_below= CellVirtualTheta(i, j, k-1, cell_values, humid_indices);

        inv_pot_temp = one / theta_virtual;
        theta_grad_z = half_value * (virt_pot_temp_above - virt_pot_temp_below) * invSpacingZ;

    } else {
        amrex::Real pottemp = cell_values(i, j, k, rhoPotTemp_comp) / rho;
        amrex::Real theta_above1 = cell_values(i, j, k+1, rhoPotTemp_comp) / cell_values(i, j, k+1, density_comp);
        amrex::Real theta_below1 = cell_values(i, j, k-1, rhoPotTemp_comp) / cell_values(i, j, k-1, density_comp);

        inv_pot_temp = one / pottemp;
        theta_grad_z = half_value * (theta_above1 - theta_below1) * invSpacingZ;
    }

    return gravity_strength * inv_pot_temp * theta_grad_z;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeBuoyFreq_EB (int i, int j, int k,
          const amrex::Array4<const amrex::EBCellFlag>& center_flag_arr,
          amrex::Real invSpacingZ,
          amrex::Real gravity_strength,
          const amrex::Array4<const amrex::Real>& cell_values,
          const MoistureSlots& humid_indices)
{
    const int density_comp       = ConsDensity_comp;
    const int rhoPotTemp_comp  = RhoPotTemp_comp;
    const int vap_idx_rich = humid_indices.qv;
    const int cloud_idx = humid_indices.qc;

    amrex::Real rho = cell_values(i, j, k, density_comp);

    bool reached_saturation = HasCloudCondensate(i, j, k, cell_values, cloud_idx);

    amrex::Real inv_pot_temp;
    amrex::Real theta_grad_z;

    const bool is_covered_above = center_flag_arr(i,j,k+1).isCovered();
    const bool is_covered_below = center_flag_arr(i,j,k-1).isCovered();

    if (reached_saturation && cloud_idx >= 0) {

        const amrex::Real theta_l = GetLiquidWaterPotTemp(i, j, k  , cell_values, humid_indices);

        inv_pot_temp = one / theta_l;

        if (is_covered_above) {

            if (is_covered_below) {
                return zero;
            }

            const amrex::Real liq_pot_temp_below = GetLiquidWaterPotTemp(i, j, k-1, cell_values, humid_indices);

            if (center_flag_arr(i,j,k-2).isCovered()) {
                theta_grad_z = (theta_l - liq_pot_temp_below) * invSpacingZ;
            } else {
                const amrex::Real liq_pot_temp_two_below = GetLiquidWaterPotTemp(i, j, k-2, cell_values, humid_indices);
                theta_grad_z = (three*theta_l - four*liq_pot_temp_below + liq_pot_temp_two_below) * half_value * invSpacingZ;
            }

        } else if (is_covered_below) {

            const amrex::Real liq_pot_temp_above = GetLiquidWaterPotTemp(i, j, k+1, cell_values, humid_indices);

            if (center_flag_arr(i,j,k+2).isCovered()) {
                theta_grad_z = (liq_pot_temp_above - theta_l) * invSpacingZ;
            } else {
                const amrex::Real liq_pot_temp_two_above = GetLiquidWaterPotTemp(i, j, k+2, cell_values, humid_indices);
                theta_grad_z = (-liq_pot_temp_two_above + four*liq_pot_temp_above - three*theta_l) * half_value * invSpacingZ;
            }

        } else {

            const amrex::Real liq_pot_temp_above = GetLiquidWaterPotTemp(i, j, k+1, cell_values, humid_indices);
            const amrex::Real liq_pot_temp_below = GetLiquidWaterPotTemp(i, j, k-1, cell_values, humid_indices);
            theta_grad_z = (liq_pot_temp_above - liq_pot_temp_below) * half_value * invSpacingZ;
        }

    } else if (vap_idx_rich >= 0) {

        const amrex::Real theta_virtual = CellVirtualTheta(i, j, k, cell_values, humid_indices);

        inv_pot_temp = one / theta_virtual;

        if (is_covered_above) {

            if (is_covered_below) {
                return zero;
            }

            const amrex::Real virt_pot_temp_below = CellVirtualTheta(i, j, k-1, cell_values, humid_indices);

            if (center_flag_arr(i,j,k-2).isCovered()) {
                theta_grad_z = (theta_virtual - virt_pot_temp_below) * invSpacingZ;
            } else {
                const amrex::Real virt_pot_temp_two_below = CellVirtualTheta(i, j, k-2, cell_values, humid_indices);
                theta_grad_z = (three*theta_virtual - four*virt_pot_temp_below + virt_pot_temp_two_below) * half_value * invSpacingZ;
            }

        } else if (is_covered_below) {

            const amrex::Real virt_pot_temp_above = CellVirtualTheta(i, j, k+1, cell_values, humid_indices);

            if (center_flag_arr(i,j,k+2).isCovered()) {
                theta_grad_z = (virt_pot_temp_above - theta_virtual) * invSpacingZ;
            } else {
                const amrex::Real virt_pot_temp_two_above = CellVirtualTheta(i, j, k+2, cell_values, humid_indices);
                theta_grad_z = (-virt_pot_temp_two_above + four*virt_pot_temp_above - three*theta_virtual) * half_value * invSpacingZ;
            }

        } else {

            const amrex::Real virt_pot_temp_above = CellVirtualTheta(i, j, k+1, cell_values, humid_indices);
            const amrex::Real virt_pot_temp_below = CellVirtualTheta(i, j, k-1, cell_values, humid_indices);
            theta_grad_z = (virt_pot_temp_above - virt_pot_temp_below) * half_value * invSpacingZ;
        }

    } else {

        const amrex::Real pottemp = cell_values(i, j, k, rhoPotTemp_comp) / rho;

        inv_pot_temp = one / pottemp;

        if (is_covered_above) {

            if (is_covered_below) {
                return zero;
            }

            const amrex::Real theta_below1 = cell_values(i, j, k-1, rhoPotTemp_comp) / cell_values(i, j, k-1, density_comp);

            if (center_flag_arr(i,j,k-2).isCovered()) {
                theta_grad_z = (pottemp - theta_below1) * invSpacingZ;
            } else {
                const amrex::Real theta_below2 = cell_values(i, j, k-2, rhoPotTemp_comp) / cell_values(i, j, k-2, density_comp);
                theta_grad_z = (three*pottemp - four*theta_below1 + theta_below2) * half_value * invSpacingZ;
            }

        } else if (is_covered_below) {

            const amrex::Real theta_above1 = cell_values(i, j, k+1, rhoPotTemp_comp) / cell_values(i, j, k+1, density_comp);

            if (center_flag_arr(i,j,k+2).isCovered()) {
                theta_grad_z = (theta_above1 - pottemp) * invSpacingZ;
            } else {
                const amrex::Real theta_above2 = cell_values(i, j, k+2, rhoPotTemp_comp) / cell_values(i, j, k+2, density_comp);
                theta_grad_z = (-theta_above2 + four*theta_above1 - three*pottemp) * half_value * invSpacingZ;
            }

        } else {

            const amrex::Real theta_above1 = cell_values(i, j, k+1, rhoPotTemp_comp) / cell_values(i, j, k+1, density_comp);
            const amrex::Real theta_below1 = cell_values(i, j, k-1, rhoPotTemp_comp) / cell_values(i, j, k-1, density_comp);
            theta_grad_z = (theta_above1 - theta_below1) * half_value * invSpacingZ;
        }
    }

    return gravity_strength * inv_pot_temp * theta_grad_z;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeVertShearSq (int i, int j, int k,
                       amrex::Real invSpacingZ,
                       const amrex::Array4<const amrex::Real>& u,
                       const amrex::Array4<const amrex::Real>& v)
{
    amrex::Real u_cell_below = half_value * (u(i, j, k-1) + u(i+1, j, k-1));
    amrex::Real u_cell_above = half_value * (u(i, j, k+1) + u(i+1, j, k+1));

    amrex::Real v_cell_below = half_value * (v(i, j, k-1) + v(i, j+1, k-1));
    amrex::Real v_cell_above = half_value * (v(i, j, k+1) + v(i, j+1, k+1));

    amrex::Real u_grad_z = half_value * (u_cell_above - u_cell_below) * invSpacingZ;
    amrex::Real v_grad_z = half_value * (v_cell_above - v_cell_below) * invSpacingZ;

    amrex::Real Vert_shear_sq = u_grad_z * u_grad_z + v_grad_z * v_grad_z;

    return Vert_shear_sq;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeVertShearSq_EB (int i, int j, int k,
                      const amrex::Array4<const amrex::EBCellFlag>& center_flag_arr,
                      const amrex::Array4<const amrex::Real>& u_volume_fraction,
                      const amrex::Array4<const amrex::Real>& v_volume_fraction,
                      amrex::Real invSpacingZ,
                      const amrex::Array4<const amrex::Real>& u,
                      const amrex::Array4<const amrex::Real>& v,
                      bool& shear_valid)
{
    auto weighted_face_avg = [=] (const amrex::Array4<const amrex::Real>& vfrac,
                         const amrex::Array4<const amrex::Real>& vel,
                         int ii, int jj, int kk, int di, int dj,
                         amrex::Real& q) -> bool
    {
        const amrex::Real f0   = vfrac(ii,    jj,    kk);
        const amrex::Real f1   = vfrac(ii+di, jj+dj, kk);
        const amrex::Real vfrac_pair_total = f0 + f1;
        if (vfrac_pair_total <= zero) { return false; }
        q = ((f0 > zero ? f0 * vel(ii,    jj,    kk) : zero) +
             (f1 > zero ? f1 * vel(ii+di, jj+dj, kk) : zero)) / vfrac_pair_total;
        return true;
    };

    auto vert_gradient_fn = [=] (const amrex::Array4<const amrex::Real>& vfrac,
                           const amrex::Array4<const amrex::Real>& vel,
                           int di, int dj, amrex::Real& vert_grad_out) -> bool
    {
        amrex::Real avg_below = zero, avg_above = zero;
        const bool has_below = !center_flag_arr(i,j,k-1).isCovered() &&
                              weighted_face_avg(vfrac, vel, i, j, k-1, di, dj, avg_below);
        const bool has_above = !center_flag_arr(i,j,k+1).isCovered() &&
                              weighted_face_avg(vfrac, vel, i, j, k+1, di, dj, avg_above);

        if (has_below && has_above) {
            vert_grad_out = half_value * (avg_above - avg_below) * invSpacingZ;
            return true;
        }

        amrex::Real c_c;
        if (!weighted_face_avg(vfrac, vel, i, j, k, di, dj, c_c)) { return false; }

        if (has_below) {
            amrex::Real avg_two_below;
            if (!center_flag_arr(i,j,k-2).isCovered() &&
                weighted_face_avg(vfrac, vel, i, j, k-2, di, dj, avg_two_below)) {
                vert_grad_out = (three * c_c - four * avg_below + avg_two_below) * half_value * invSpacingZ;
            } else {
                vert_grad_out = (c_c - avg_below) * invSpacingZ;
            }
            return true;
        }

        if (has_above) {
            amrex::Real avg_two_above;
            if (!center_flag_arr(i,j,k+2).isCovered() &&
                weighted_face_avg(vfrac, vel, i, j, k+2, di, dj, avg_two_above)) {
                vert_grad_out = (-avg_two_above + four * avg_above - three * c_c) * half_value * invSpacingZ;
            } else {
                vert_grad_out = (avg_above - c_c) * invSpacingZ;
            }
            return true;
        }

        return false;
    };

    amrex::Real u_grad_z, v_grad_z;
    if (!vert_gradient_fn(u_volume_fraction, u, 1, 0, u_grad_z) ||
        !vert_gradient_fn(v_volume_fraction, v, 0, 1, v_grad_z)) {
        shear_valid = false;
        return zero;
    }
    shear_valid = true;

    amrex::Real Vert_shear_sq = u_grad_z * u_grad_z + v_grad_z * v_grad_z;

    return Vert_shear_sq;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
ComputeStabilityRatio (amrex::Real moist_buoyancy_sq, amrex::Real Vert_shear_sq)
{
    amrex::Real shear_sq_floored = amrex::max(Vert_shear_sq, amrex::Real(1.0e-10));
    return moist_buoyancy_sq / shear_sq_floored;
}

template <typename RT>
AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
RT
StabilityDamping (RT Ri, RT critical_richardson)
{
    RT stability_scale = RT(0.);
    if (Ri >= critical_richardson) {
        stability_scale = RT(0.);
    } else if (Ri > RT(0.) && Ri < critical_richardson) {
        stability_scale = std::sqrt(amrex::max(RT(0.), RT(1.) - Ri / critical_richardson));
    } else {
        stability_scale = RT(1.);
    }
    return stability_scale;
}

#endif
