#ifndef ATMSIM_BUOYANCY_UTILS_H_
#define ATMSIM_BUOYANCY_UTILS_H_

#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_Constants.H>
#include <AMReX_EBCellFlag.H>

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_dry_relpert (int& i, int& j, int& k,
                        const amrex::Real& gravity_device,
                        const amrex::Array4<const amrex::Real>& ref_density_arr,
                        const amrex::Array4<const amrex::Real>& theta_ref_arr,
                        const amrex::Array4<const amrex::Real>& cell_values)
{
    amrex::Real theta_cons_hi = cell_values(i,j,k  ,RhoPotTemp_comp)/cell_values(i,j,k  ,ConsDensity_comp);
    amrex::Real theta_cons_lo = cell_values(i,j,k-1,RhoPotTemp_comp)/cell_values(i,j,k-1,ConsDensity_comp);

    amrex::Real  theta_cons_wface = half_value * (theta_cons_lo + theta_cons_hi);
    amrex::Real theta_ref_wface = half_value * (theta_ref_arr(i,j,k) + theta_ref_arr(i,j,k-1));
    amrex::Real     rho_ref_wface = half_value * (ref_density_arr(i,j,k) + ref_density_arr(i,j,k-1));

    return (-rho_ref_wface * gravity_device * (theta_cons_wface - theta_ref_wface) / theta_ref_wface);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_dry_relpert_eb (int& i, int& j, int& k,
                           const amrex::Real& gravity_device,
                           const amrex::Array4<const amrex::Real>& ref_density_arr,
                           const amrex::Array4<const amrex::Real>& theta_ref_arr,
                           const amrex::Array4<const amrex::Real>& cell_values,
                           amrex::Array4<amrex::EBCellFlag const> const& flag)
{
    if (flag(i,j,k).isMultiValued() || flag(i,j,k-1).isMultiValued() ||
        (flag(i,j,k).isCovered() && flag(i,j,k-1).isCovered())) {
        return zero;
    }

    amrex::Real buoy_force = zero;
    if (flag(i,j,k).isCovered()) {
        int kk = k-1;
        if (flag.contains(i,j,k-2) &&
            (flag(i,j,k-2).isRegular() || flag(i,j,k-2).isSingleValued()) &&
            cell_values.contains(i,j,k-2) && ref_density_arr.contains(i,j,k-2) &&
            theta_ref_arr.contains(i,j,k-2)) {
            kk = k-2;
        }
        amrex::Real theta_cons_lo = cell_values(i,j,k-1,RhoPotTemp_comp)/cell_values(i,j,k-1,ConsDensity_comp);
        amrex::Real theta_cons_lolo = cell_values(i,j,kk,RhoPotTemp_comp)/cell_values(i,j,kk,ConsDensity_comp);
        amrex::Real  theta_cons_wface = half_value * (three*theta_cons_lo - theta_cons_lolo);
        amrex::Real theta_ref_wface = half_value * (three*theta_ref_arr(i,j,k-1) - theta_ref_arr(i,j,kk));
        amrex::Real     rho_ref_wface = half_value * (three*ref_density_arr(i,j,k-1) - ref_density_arr(i,j,kk));
        buoy_force = -rho_ref_wface * gravity_device * (theta_cons_wface - theta_ref_wface) / theta_ref_wface;
    } else if (flag(i,j,k-1).isCovered()) {
        int kk = k;
        if (flag.contains(i,j,k+1) &&
            (flag(i,j,k+1).isRegular() || flag(i,j,k+1).isSingleValued()) &&
            cell_values.contains(i,j,k+1) && ref_density_arr.contains(i,j,k+1) &&
            theta_ref_arr.contains(i,j,k+1)) {
            kk = k+1;
        }
        amrex::Real theta_cons_hihi = cell_values(i,j,kk,RhoPotTemp_comp)/cell_values(i,j,kk,ConsDensity_comp);
        amrex::Real theta_cons_hi = cell_values(i,j,k,RhoPotTemp_comp)/cell_values(i,j,k,ConsDensity_comp);
        amrex::Real  theta_cons_wface = half_value * (three*theta_cons_hi - theta_cons_hihi);
        amrex::Real theta_ref_wface = half_value * (three*theta_ref_arr(i,j,k) - theta_ref_arr(i,j,kk));
        amrex::Real     rho_ref_wface = half_value * (three*ref_density_arr(i,j,k) - ref_density_arr(i,j,kk));
        buoy_force = -rho_ref_wface * gravity_device * (theta_cons_wface - theta_ref_wface) / theta_ref_wface;
    } else {
        amrex::Real theta_cons_hi = cell_values(i,j,k  ,RhoPotTemp_comp)/cell_values(i,j,k  ,ConsDensity_comp);
        amrex::Real theta_cons_lo = cell_values(i,j,k-1,RhoPotTemp_comp)/cell_values(i,j,k-1,ConsDensity_comp);
        amrex::Real  theta_cons_wface = half_value * (theta_cons_lo + theta_cons_hi);
        amrex::Real theta_ref_wface = half_value * (theta_ref_arr(i,j,k) + theta_ref_arr(i,j,k-1));
        amrex::Real     rho_ref_wface = half_value * (ref_density_arr(i,j,k) + ref_density_arr(i,j,k-1));
        buoy_force = -rho_ref_wface * gravity_device * (theta_cons_wface - theta_ref_wface) / theta_ref_wface;
    }
    return buoy_force;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_density_pert (int& i, int& j, int& k,
                  const amrex::Real& gravity_device,
                  const amrex::Array4<const amrex::Real>& ref_density_arr,
                  const amrex::Array4<const amrex::Real>& qv_ref_arr,
                  const amrex::Array4<const amrex::Real>& cell_values,
                  const amrex::Array4<const amrex::Real>& total_water_arr)
{
    amrex::Real rho_pert_top = cell_values(i,j,k  ,ConsDensity_comp) * (one +  total_water_arr(i,j,k  )) -
                             ref_density_arr(i,j,k           ) * (one + qv_ref_arr(i,j,k  ));
    amrex::Real rho_pert_bot = cell_values(i,j,k-1,ConsDensity_comp) * (one +  total_water_arr(i,j,k-1)) -
                             ref_density_arr(i,j,k-1         ) * (one + qv_ref_arr(i,j,k-1));
    return( gravity_device * half_value * ( rho_pert_top + rho_pert_bot ) );
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_density_pert_eb (int& i, int& j, int& k,
                     const amrex::Real& gravity_device,
                     const amrex::Array4<const amrex::Real>& ref_density_arr,
                     const amrex::Array4<const amrex::Real>& qv_ref_arr,
                     const amrex::Array4<const amrex::Real>& cell_values,
                     const amrex::Array4<const amrex::Real>& total_water_arr,
                     amrex::Array4<amrex::EBCellFlag const> const& flag)
{
    if (flag(i,j,k).isMultiValued() || flag(i,j,k-1).isMultiValued() ||
        (flag(i,j,k).isCovered() && flag(i,j,k-1).isCovered())) {
        return zero;
    }

    amrex::Real buoy_force = zero;
    if (flag(i,j,k).isCovered()) {
        int kk = k-1;
        if (flag.contains(i,j,k-2) &&
            (flag(i,j,k-2).isRegular() || flag(i,j,k-2).isSingleValued()) &&
            cell_values.contains(i,j,k-2) && ref_density_arr.contains(i,j,k-2) &&
            qv_ref_arr.contains(i,j,k-2) && total_water_arr.contains(i,j,k-2)) {
            kk = k-2;
        }
        amrex::Real rho_pert_bot = cell_values(i,j,k-1,ConsDensity_comp) * (one + total_water_arr(i,j,k-1)) -
                                ref_density_arr(i,j,k-1) * (one + qv_ref_arr(i,j,k-1));
        amrex::Real density_pert_lolo = cell_values(i,j,kk,ConsDensity_comp) * (one + total_water_arr(i,j,kk)) -
                                  ref_density_arr(i,j,kk) * (one + qv_ref_arr(i,j,kk));
        buoy_force = gravity_device * half_value * (three*rho_pert_bot - density_pert_lolo);
    } else if (flag(i,j,k-1).isCovered()) {
        int kk = k;
        if (flag.contains(i,j,k+1) &&
            (flag(i,j,k+1).isRegular() || flag(i,j,k+1).isSingleValued()) &&
            cell_values.contains(i,j,k+1) && ref_density_arr.contains(i,j,k+1) &&
            qv_ref_arr.contains(i,j,k+1) && total_water_arr.contains(i,j,k+1)) {
            kk = k+1;
        }
        amrex::Real rho_pert_top = cell_values(i,j,k,ConsDensity_comp) * (one + total_water_arr(i,j,k)) -
                                ref_density_arr(i,j,k) * (one + qv_ref_arr(i,j,k));
        amrex::Real density_pert_hihi = cell_values(i,j,kk,ConsDensity_comp) * (one + total_water_arr(i,j,kk)) -
                                  ref_density_arr(i,j,kk) * (one + qv_ref_arr(i,j,kk));
        buoy_force = gravity_device * half_value * (three*rho_pert_top - density_pert_hihi);
    } else {
        amrex::Real rho_pert_top = cell_values(i,j,k  ,ConsDensity_comp) * (one +  total_water_arr(i,j,k  )) -
                                 ref_density_arr(i,j,k           ) * (one + qv_ref_arr(i,j,k  ));
        amrex::Real rho_pert_bot = cell_values(i,j,k-1,ConsDensity_comp) * (one +  total_water_arr(i,j,k-1)) -
                                 ref_density_arr(i,j,k-1         ) * (one + qv_ref_arr(i,j,k-1));
        buoy_force = gravity_device * half_value * ( rho_pert_top + rho_pert_bot );
    }
    return buoy_force;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_dry_temp_pert (int& i, int& j, int& k,
                    const amrex::Real& gravity_device,
                    const amrex::Array4<const amrex::Real>& ref_density_arr,
                    const amrex::Array4<const amrex::Real>& ref_pressure_arr,
                    const amrex::Array4<const amrex::Real>& theta_ref_arr,
                    const amrex::Array4<const amrex::Real>& cell_values)
{
    amrex::Real temp_ref_hi = getTempFromPressureTheta(ref_pressure_arr(i,j,k), theta_ref_arr(i,j,k), dry_r_over_spheat);
    amrex::Real  temp_hi = getTempFromRhoRhoTheta(cell_values(i,j,k  ,ConsDensity_comp), cell_values(i,j,k  ,RhoPotTemp_comp));

    amrex::Real temp_ref_lo = getTempFromPressureTheta(ref_pressure_arr(i,j,k-1), theta_ref_arr(i,j,k-1), dry_r_over_spheat);
    amrex::Real  temp_lo = getTempFromRhoRhoTheta(cell_values(i,j,k-1,ConsDensity_comp), cell_values(i,j,k-1,RhoPotTemp_comp));

    amrex::Real temp_relpert_hi = (temp_hi-temp_ref_hi)/temp_ref_hi;
    amrex::Real temp_relpert_lo = (temp_lo-temp_ref_lo)/temp_ref_lo;

    amrex::Real temp_relpert_avg = half_value * (temp_relpert_hi + temp_relpert_lo);
    amrex::Real rho_ref_avg = half_value * (ref_density_arr(i,j,k) + ref_density_arr(i,j,k-1));

    return ( -rho_ref_avg * gravity_device * temp_relpert_avg);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_dry_theta_pert (int& i, int& j, int& k,
                     const amrex::Real& gravity_device,
                     const amrex::Array4<const amrex::Real>& ref_density_arr,
                     const amrex::Array4<const amrex::Real>& theta_ref_arr,
                     const amrex::Array4<const amrex::Real>& cell_primitives)
{
    amrex::Real theta_relpert_hi = (cell_primitives(i,j,k  ,PrimPotTemp_comp) - theta_ref_arr(i,j,k  )) / theta_ref_arr(i,j,k  );
    amrex::Real theta_relpert_lo = (cell_primitives(i,j,k-1,PrimPotTemp_comp) - theta_ref_arr(i,j,k-1)) / theta_ref_arr(i,j,k-1);

    amrex::Real theta_relpert_avg = half_value * (theta_relpert_hi + theta_relpert_lo);
    amrex::Real  rho_ref_avg = half_value * (ref_density_arr(i,j,k) + ref_density_arr(i,j,k-1));

    return ( -rho_ref_avg * gravity_device * theta_relpert_avg);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_moist_temp_pert (int& i, int& j, int& k,
                      const int& n_micro_vars,
                      const amrex::Real& gravity_device,
                      const amrex::Array4<const amrex::Real>& ref_density_arr,
                      const amrex::Array4<const amrex::Real>& theta_ref_arr,
                      const amrex::Array4<const amrex::Real>& qv_ref_arr,
                      const amrex::Array4<const amrex::Real>& ref_pressure_arr,
                      const amrex::Array4<const amrex::Real>& cell_primitives,
                      const amrex::Array4<const amrex::Real>& cell_values,
                      const amrex::Array4<const amrex::Real>& total_water_arr)
{
    amrex::Real qv_upper = (n_micro_vars >= 1) ? cell_primitives(i,j,k  ,PrimMoist1_comp) : zero;
    amrex::Real qv_bot = (n_micro_vars >= 1) ? cell_primitives(i,j,k-1,PrimMoist1_comp) : zero;

    amrex::Real temp_ref_hi = getTempFromPressureTheta(ref_pressure_arr(i,j,k  ), theta_ref_arr(i,j,k  ), dry_r_over_spheat);
    amrex::Real temp_ref_lo = getTempFromPressureTheta(ref_pressure_arr(i,j,k-1), theta_ref_arr(i,j,k-1), dry_r_over_spheat);

    amrex::Real temp_dens_hi  = getTempFromRhoRhoTheta(cell_values(i,j,k  ,ConsDensity_comp), cell_values(i,j,k  ,RhoPotTemp_comp), qv_upper) - temp_ref_hi;
    amrex::Real temp_dens_lo  = getTempFromRhoRhoTheta(cell_values(i,j,k-1,ConsDensity_comp), cell_values(i,j,k-1,RhoPotTemp_comp), qv_bot) - temp_ref_lo;

    amrex::Real qv_ref_hi = qv_ref_arr(i,j,k  );
    amrex::Real qv_ref_lo = qv_ref_arr(i,j,k-1);

    amrex::Real q_hi = virtual_temp_coef * (qv_upper-qv_ref_hi) - (total_water_arr(i,j,k  )-qv_upper) + temp_dens_hi/temp_ref_hi;
    amrex::Real q_lo = virtual_temp_coef * (qv_bot-qv_ref_lo) - (total_water_arr(i,j,k-1)-qv_bot) + temp_dens_lo/temp_ref_lo;

    amrex::Real q_wface = half_value  * (q_hi + q_lo);

    amrex::Real rho_ref_mean = half_value * (ref_density_arr(i,j,k) + ref_density_arr(i,j,k-1));

    return ( -rho_ref_mean * gravity_device * q_wface);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real
buoyancy_moist_theta_pert (int& i, int& j, int& k,
                       const int& n_micro_vars,
                       const amrex::Real& gravity_device,
                       const amrex::Array4<const amrex::Real>& ref_density_arr,
                       const amrex::Array4<const amrex::Real>& theta_ref_arr,
                       const amrex::Array4<const amrex::Real>& qv_ref_arr,
                       const amrex::Array4<const amrex::Real>& cell_primitives,
                       const amrex::Array4<const amrex::Real>& total_water_arr)
{
    amrex::Real qv_upper = (n_micro_vars >= 1) ? cell_primitives(i,j,k  ,PrimMoist1_comp) : zero;
    amrex::Real qv_bot = (n_micro_vars >= 1) ? cell_primitives(i,j,k-1,PrimMoist1_comp) : zero;

    amrex::Real total_water_hi = total_water_arr(i,j,k  ) - qv_upper;
    amrex::Real total_water_lo = total_water_arr(i,j,k-1) - qv_bot;

    amrex::Real theta_pert_hi = cell_primitives(i,j,k  ,PrimPotTemp_comp) - theta_ref_arr(i,j,k  );
    amrex::Real theta_pert_lo = cell_primitives(i,j,k-1,PrimPotTemp_comp) - theta_ref_arr(i,j,k-1);

    amrex::Real qv_ref_hi = qv_ref_arr(i,j,k  );
    amrex::Real qv_ref_lo = qv_ref_arr(i,j,k-1);

    amrex::Real q_hi = virtual_temp_coef * (qv_upper-qv_ref_hi) - total_water_hi + theta_pert_hi/theta_ref_arr(i,j,k  );
    amrex::Real q_lo = virtual_temp_coef * (qv_bot-qv_ref_lo) - total_water_lo + theta_pert_lo/theta_ref_arr(i,j,k-1);

    amrex::Real q_wface  = half_value * (q_hi + q_lo);

    amrex::Real rho_ref_mean = half_value * (ref_density_arr(i,j,k) + ref_density_arr(i,j,k-1));

    return ( -rho_ref_mean * gravity_device * q_wface);
}


#endif
