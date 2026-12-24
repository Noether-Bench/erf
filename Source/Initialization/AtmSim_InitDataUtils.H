#ifndef ATMSIM_METGRIDUTIL_H_
#define ATMSIM_METGRIDUTIL_H_

#include <AMReX_Math.H>

#include <cmath>
#include "AtmSim_Constants.H"
#include <limits>

#include <ATMSIM.H>
#include <ATMSIM_STATE_LAW.H>
#include <ATMSIM_SkinTemperature.H>
#include <ATMSIM_Utils.H>
#include <AtmSim_ProbCommon.H>
#include <AtmSim_HSEUtils.H>
#include <AtmSim_RefStateParams.H>

constexpr int METGRID_LEVEL_LIMIT = 256;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
sfc_pressure_from_metgrid (const bool debug_sfc_pres,
                          const int psfc_present,
                          const amrex::Real file_sfc_pres,
                          const amrex::Real z_sfc_val,
                          const amrex::Real P00,
                          const amrex::Real T00,
                          const amrex::Real TLP,
                          amrex::Real& pressure)
{
    pressure = std::numeric_limits<amrex::Real>::quiet_NaN();
    if (debug_sfc_pres) {
        pressure = amrex::Real(100000.0);
        return true;
    }
    if (psfc_present == 1) {
        if (!amrex::Math::isfinite(file_sfc_pres) || file_sfc_pres <= amrex::Real(0.0)) {
            return false;
        }
        pressure = file_sfc_pres;
        return true;
    }

    if (!amrex::Math::isfinite(z_sfc_val) || !amrex::Math::isfinite(P00) || P00 <= amrex::Real(0.0) ||
        !amrex::Math::isfinite(T00) || T00 <= amrex::Real(0.0) ||
        !amrex::Math::isfinite(TLP) || TLP <= amrex::Real(0.0)) {
        return false;
    }
    const amrex::Real ToA = T00 / TLP;
    const amrex::Real sqrt_arg =
        ToA*ToA - amrex::Real(2.0) * GRAVITY_ACCEL * z_sfc_val / (TLP * R_d);
    if (!amrex::Math::isfinite(sqrt_arg) || sqrt_arg < amrex::Real(0.0)) {
        return false;
    }
    const amrex::Real exponent = -ToA + std::sqrt(sqrt_arg);
    const amrex::Real result = P00 * std::exp(exponent);
    if (!amrex::Math::isfinite(result) || result <= amrex::Real(0.0)) {
        return false;
    }
    pressure = result;
    return true;
}

void
load_from_metgrid (int lev,
                   int time_slot,
                   const amrex::Box& domain,
                   const std::string& fname,
                   std::string& raw_time_label,
                   double& raw_epoch_secs,
                   int& psfc_present,
                   int& msf_present,
                   int& sst_present,
                   int& tsk_present,
                   int& lmask_present,
                   int& raw_nx,
                   int& raw_ny,
                   amrex::Real& raw_dx,
                   amrex::Real& raw_dy,
                   amrex::FArrayBox& raw_vel_u_fab,
                   amrex::FArrayBox& raw_vel_v_fab,
                   amrex::FArrayBox& raw_temp_fab,
                   amrex::FArrayBox& raw_relhum_fab,
                   amrex::FArrayBox& raw_pres_fab,
                   amrex::FArrayBox& raw_ght_fab,
                   amrex::FArrayBox& raw_terrain_fab,
                   amrex::FArrayBox& raw_psfc_fab,
                   amrex::FArrayBox& raw_msfu_fab,
                   amrex::FArrayBox& raw_msfv_fab,
                   amrex::FArrayBox& raw_msfm_fab,
                   amrex::FArrayBox& raw_sst_fab,
                   amrex::FArrayBox& raw_tsk_fab,
                   amrex::FArrayBox& raw_lat_fab,
                   amrex::FArrayBox& raw_lon_fab,
                   amrex::IArrayBox& raw_lmask_iab,
                   amrex::Geometry& geom);

void
fill_terrain_from_metgrid (NodalTerrainScheme terrain_scheme,
                           amrex::Geometry& geom,
                           amrex::MultiFab* z_phys_nd,
                           amrex::FArrayBox& raw_terrain_fab);

void
fill_state_from_metgrid (const int lev,
                         const int time_slot,
                         const bool moisture_active,
                         const bool interp_pottemp,
                         const bool metsrc_debug_quiescent,
                         const bool metsrc_debug_isothermal,
                         const bool metsrc_debug_dry,
                         const bool metsrc_basic_linear,
                         const bool metsrc_use_below_surface,
                         const bool metsrc_use_surface,
                         const bool metsrc_retain_surface,
                         const amrex::Real metsrc_proximity,
                         const int metsrc_interp_order,
                         const int force_sfc_level,
                         const amrex::Real rd_cp_ratio,
                         amrex::Box& tile_cc,
                         amrex::Box& tile_u,
                         amrex::Box& tile_v,
                         amrex::Box& tile_w,
                         amrex::FArrayBox& state_fab,
                         amrex::FArrayBox& vel_u_fab,
                         amrex::FArrayBox& vel_v_fab,
                         amrex::FArrayBox& vel_w_fab,
                         amrex::FArrayBox& height_nd_fab,
                         const amrex::FArrayBox& raw_ght_fab,
                         const amrex::FArrayBox& raw_vel_u_fab,
                         const amrex::FArrayBox& raw_vel_v_fab,
                         const amrex::FArrayBox& raw_temp_fab,
                         const amrex::FArrayBox& raw_relhum_fab,
                         const amrex::FArrayBox& raw_pres_fab,
                         amrex::FArrayBox& work_src_fab,
                         amrex::FArrayBox& work_dst_fab,
                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& bc_scratch_xlo,
                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& bc_scratch_xhi,
                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& bc_scratch_ylo,
                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& bc_scratch_yhi,
                         const amrex::Array4<const int>& mask_cell_arr,
                         const amrex::Array4<const int>& mask_xface_arr,
                         const amrex::Array4<const int>& mask_yface_arr);

void
fill_msfs_from_metgrid (const bool metsrc_debug_mapscale,
                        amrex::FArrayBox& map_u_fab,
                        amrex::FArrayBox& map_v_fab,
                        amrex::FArrayBox& map_m_fab,
                        const int& msf_present,
                        amrex::FArrayBox& raw_map_u_fab,
                        amrex::FArrayBox& raw_map_v_fab,
                        amrex::FArrayBox& raw_map_m_fab);


void
fill_base_state_from_metgrid (const bool moisture_active,
                              const bool metsrc_debug_surfpress,
                              const amrex::Real rd_cp_ratio,
                              const amrex::Box& domain,
                              const amrex::Box& owned_box,
                              const int& psfc_present,
                              amrex::FArrayBox& state_fab,
                              amrex::FArrayBox& dens_hse_fab,
                              amrex::FArrayBox& pres_hse_fab,
                              amrex::FArrayBox& exner_hse_fab,
                              amrex::FArrayBox& pottemp_hse_fab,
                              amrex::FArrayBox& vapor_hse_fab,
                              amrex::FArrayBox& height_nd_fab,
                              amrex::FArrayBox& height_cc_fab,
                              const amrex::FArrayBox& raw_psfc_fab,
                              const amrex::FArrayBox& raw_terrain_fab,
                              int* base_state_status,
                              const ReferenceStateParams& bsp);

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
amrex::Real
poly_interp (const int& order,
             amrex::Real* x,
             amrex::Real* y,
             const amrex::Real& dst_x)
{
    amrex::Real Px = zero;
    for (int i=0; i <= order; i++) {
        amrex::Real n = one;
        amrex::Real d = one;
        for (int k=0; k <= order; k++) {
            if (k == i) continue;
            n *= dst_x-x[k];
            d *= x[i]-x[k];
        }
        if (d != zero) {
            Px += y[i]*n/d;
        }
    }
    return Px;
}

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
void
poly_stencil_setup (char field_kind,
                const bool& interp_on_pres,
                const int& src_npts,
                const int& dst_npts,
                const int& order,
                const int& i,
                const int& j,
                amrex::Real* src_x_z,
                amrex::Real* src_x_p,
                amrex::Real* src_y,
                amrex::Real* dst_x_z,
                amrex::Real* dst_x_p,
                amrex::Real* dst_y)
{

    amrex::Real std_atm_height_coef = amrex::Real(11880.516);
    amrex::Real std_atm_pressure_exp = amrex::Real(0.1902632);
    amrex::Real std_atm_lapse_rate = amrex::Real(0.0065);

    amrex::ignore_unused(i,j);
#ifndef AMREX_USE_GPU
    bool debug = false;
#endif

    for (int dst_k=0; dst_k < dst_npts; dst_k++) {
#ifndef AMREX_USE_GPU
        if (debug) amrex::Print() << "dst_k=" << dst_k;
#endif
        bool extrapolating = true;
        int kl, kr;
        for (int ko=0; ko < src_npts-1; ko++) {
            amrex::Real a = dst_x_z[dst_k]-src_x_z[ko];
            amrex::Real b = dst_x_z[dst_k]-src_x_z[ko+1];
            if (a*b <= zero) {
                kl = ko;
                kr = ko+1;
                extrapolating = false;
                break;
            }
        }

        if (extrapolating) {
            if (field_kind == 'T') {
                amrex::Real extrap_depth_pres = dst_x_p[dst_k]-src_x_p[0];
                amrex::Real mean_extrap_pres = half_value*(dst_x_p[dst_k]+src_x_p[0]);
                amrex::Real extrap_start_temp = src_y[0]*std::pow(src_x_p[0]/amrex::Real(100000.0), dry_r_over_spheat);
                amrex::Real dheightDp = std_atm_height_coef*std_atm_pressure_exp*std::pow(mean_extrap_pres/amrex::Real(100.0), std_atm_pressure_exp-one);
                amrex::Real dZ = dheightDp*(extrap_depth_pres/amrex::Real(100.0));
                amrex::Real dT = dZ*std_atm_lapse_rate;
                dst_y[dst_k] = (extrap_start_temp+dT)*std::pow(amrex::Real(100000.0)/dst_x_p[dst_k], dry_r_over_spheat);
            } else {
                dst_y[dst_k] = src_y[0];
            }
            continue;
        }

        if (order%2 != 0) {
            if ((kl-((order+1)/2-1) >= 0) && (kr+((order+1)/2-1) <= src_npts-1)) {
                int win_first_k = kl-(((order+1)/2)-1);
                int klast = win_first_k+order;
#ifndef AMREX_USE_GPU
                int ksize = klast-win_first_k;
                if (debug) amrex::Print() << "  (1a)  order=" << order << "  dst_x_z=" << dst_x_z[dst_k] << "  dst_x_p=" << dst_x_p[dst_k] << "  kl=" << kl << "  kr=" << kr << "  win_first_k=" << win_first_k << "  klast=" << klast << std::endl;
#endif
                amrex::Real dst_x;
                amrex::GpuArray<amrex::Real,9> src_x_sub;
                amrex::Real* src_x_sub_p = src_x_sub.data();
                if (interp_on_pres) {
                    dst_x = dst_x_p[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_p[k]; }
                } else {
                    dst_x = dst_x_z[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_z[k]; }
                }
                amrex::GpuArray<amrex::Real,9> src_y_sub;
                amrex::Real* src_y_sub_p = src_y_sub.data();
                for (int k=win_first_k; k <= klast; k++) { src_y_sub_p[k-win_first_k] = src_y[k]; }
#ifndef AMREX_USE_GPU
                if (debug) {
                    amrex::Print() << "    src_x_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_x_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                    amrex::Print() << "    src_y_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_y_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                }
#endif
                dst_y[dst_k] = poly_interp(order, src_x_sub_p, src_y_sub_p, dst_x);
            } else {
                int win_first_k = kl;
                int klast = kr;
#ifndef AMREX_USE_GPU
                int ksize = klast-win_first_k+1;
                if (debug) amrex::Print() << "  (1b)  order=" << order << "  dst_x=" << dst_x_z[dst_k] << "  dst_x_p=" << dst_x_p[dst_k] << "  kl=" << kl << "  kr=" << kr << "  win_first_k=" << win_first_k << "  klast=" << klast << std::endl;
#endif
                amrex::Real dst_x;
                amrex::GpuArray<amrex::Real,2> src_x_sub;
                amrex::GpuArray<amrex::Real,2> src_y_sub;
                amrex::Real* src_x_sub_p = src_x_sub.data();
                amrex::Real* src_y_sub_p = src_y_sub.data();
                if (interp_on_pres) {
                    dst_x = dst_x_p[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_p[k]; }
                } else {
                    dst_x = dst_x_z[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_z[k]; }
                }
                for (int k=win_first_k; k <= klast; k++) { src_y_sub_p[k-win_first_k] = src_y[k]; }
#ifndef AMREX_USE_GPU
                if (debug) {
                    amrex::Print() << "    src_x_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_x_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                    amrex::Print() << "    src_y_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_y_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                }
#endif
                dst_y[dst_k] = poly_interp(1, src_x_sub_p, src_y_sub_p, dst_x);
            }
        } else if (order%2 == 0) {
            if ((kl-(order/2) >= 0) && (kr+order/2 <= src_npts-1)) {
                amrex::Real dst_y_left, dst_y_right;
                {
                    int win_first_k = kl-(order/2-1);
                    int klast = win_first_k+order;
#ifndef AMREX_USE_GPU
                    int ksize = klast-win_first_k;
                    if (debug) amrex::Print() << "  (2a)  order=" << order << "  dst_x_z=" << dst_x_z[dst_k] << "  dst_x_p=" << dst_x_p[dst_k] << "  kl=" << kl << "  kr=" << kr << "  win_first_k=" << win_first_k << "  klast=" << klast << std::endl;
#endif
                    amrex::Real dst_x;
                    amrex::GpuArray<amrex::Real,10> src_x_sub;
                    amrex::GpuArray<amrex::Real,10> src_y_sub;
                    amrex::Real* src_x_sub_p = src_x_sub.data();
                    amrex::Real* src_y_sub_p = src_y_sub.data();
                    if (interp_on_pres) {
                        dst_x = dst_x_p[dst_k];
                        for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_p[k]; }
                    } else {
                        dst_x = dst_x_z[dst_k];
                        for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_z[k]; }
                    }
                    for (int k=win_first_k; k <= klast; k++) { src_y_sub_p[k-win_first_k] = src_y[k]; }
#ifndef AMREX_USE_GPU
                    if (debug) {
                        amrex::Print() << "    src_x_sub_p = [";
                        for (int k=0; k < ksize; k++) amrex::Print() << " " << src_x_sub_p[k];
                        amrex::Print() << "]" << std::endl;
                        amrex::Print() << "    src_y_sub_p = [";
                        for (int k=0; k < ksize; k++) amrex::Print() << " " << src_y_sub_p[k];
                        amrex::Print() << "]" << std::endl;
                    }
#endif
                    dst_y_left = poly_interp(order, src_x_sub_p, src_y_sub_p, dst_x);
                }
                {
                    int win_first_k = kl-order/2;
                    int klast = win_first_k+order;
#ifndef AMREX_USE_GPU
                    int ksize = klast-win_first_k;
                    if (debug) amrex::Print() << "dst_k=" << dst_k << "  (2b)  order=" << order << "  dst_x_z=" << dst_x_z[dst_k] << "  dst_x_p=" << dst_x_p[dst_k] << "  kl=" << kl << "  kr=" << kr << "  win_first_k=" << win_first_k << "  klast=" << klast << std::endl;
#endif
                    amrex::Real dst_x;
                    amrex::GpuArray<amrex::Real,10> src_x_sub;
                    amrex::GpuArray<amrex::Real,10> src_y_sub;
                    amrex::Real* src_x_sub_p = src_x_sub.data();
                    amrex::Real* src_y_sub_p = src_y_sub.data();
                    if (interp_on_pres) {
                        dst_x = dst_x_p[dst_k];
                        for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_p[k]; }
                    } else {
                        dst_x = dst_x_z[dst_k];
                        for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_z[k]; }
                    }
                    for (int k=win_first_k; k <= klast; k++) { src_y_sub_p[k-win_first_k] = src_y[k]; }
#ifndef AMREX_USE_GPU
                    if (debug) {
                        amrex::Print() << "    src_x_sub_p = [";
                        for (int k=0; k < ksize; k++) amrex::Print() << " " << src_x_sub_p[k];
                        amrex::Print() << "]" << std::endl;
                        amrex::Print() << "    src_y_sub_p = [";
                        for (int k=0; k < ksize; k++) amrex::Print() << " " << src_y_sub_p[k];
                        amrex::Print() << "]" << std::endl;
                    }
#endif
                    dst_y_right = poly_interp(order, src_x_sub_p, src_y_sub_p, dst_x);
                }
                dst_y[dst_k] = half_value*(dst_y_left+dst_y_right);
            } else if ((kl-(order/2-1) >= 0) && (kr+order/2 <= src_npts-1)) {
                int win_first_k = kl-(order/2-1);
                int klast = win_first_k+order;
#ifndef AMREX_USE_GPU
                int ksize = klast-win_first_k;
                if (debug) amrex::Print() << "  (3)  order=" << order << "  dst_x_z=" << dst_x_z[dst_k] << "  dst_x_p=" << dst_x_p[dst_k] << "  kl=" << kl << "  kr=" << kr << "  win_first_k=" << win_first_k << "  klast=" << klast << std::endl;
#endif
                amrex::Real dst_x;
                amrex::GpuArray<amrex::Real,10> src_x_sub;
                amrex::GpuArray<amrex::Real,10> src_y_sub;
                amrex::Real* src_x_sub_p = src_x_sub.data();
                amrex::Real* src_y_sub_p = src_y_sub.data();
                if (interp_on_pres) {
                    dst_x = dst_x_p[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_p[k]; }
                } else {
                    dst_x = dst_x_z[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_z[k]; }
                }
                for (int k=win_first_k; k <= klast; k++) { src_y_sub_p[k-win_first_k] = src_y[k]; }
#ifndef AMREX_USE_GPU
                if (debug) {
                    amrex::Print() << "    src_x_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_x_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                    amrex::Print() << "    src_y_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_y_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                }
#endif
                dst_y[dst_k] = poly_interp(order, src_x_sub_p, src_y_sub_p, dst_x);
            } else if ((kl-order/2 >= 0) && (kr+order/2-1 <= src_npts-1)) {
                int win_first_k = kl-order/2;
                int klast = win_first_k+order;
#ifndef AMREX_USE_GPU
                int ksize = klast-win_first_k;
                if (debug) amrex::Print() << "  (4)  order=" << order << "  dst_x_z=" << dst_x_z[dst_k] << "  dst_x_p=" << dst_x_p[dst_k] << "  kl=" << kl << "  kr=" << kr << "  win_first_k=" << win_first_k << "  klast=" << klast << std::endl;
#endif
                amrex::Real dst_x;
                amrex::GpuArray<amrex::Real,10> src_x_sub;
                amrex::GpuArray<amrex::Real,10> src_y_sub;
                amrex::Real* src_x_sub_p = src_x_sub.data();
                amrex::Real* src_y_sub_p = src_y_sub.data();
                if (interp_on_pres) {
                    dst_x = dst_x_p[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_p[k]; }
                } else {
                    dst_x = dst_x_z[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_z[k]; }
                }
                for (int k=win_first_k; k <= klast; k++) { src_y_sub_p[k-win_first_k] = src_y[k]; }
#ifndef AMREX_USE_GPU
                if (debug) {
                    amrex::Print() << "    src_x_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_x_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                    amrex::Print() << "    src_y_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_y_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                }
#endif
                dst_y[dst_k] = poly_interp(order, src_x_sub_p, src_y_sub_p, dst_x);
            } else {
                int win_first_k = kl;
                int klast = kr;
#ifndef AMREX_USE_GPU
                int ksize = klast-win_first_k+1;
                if (debug) amrex::Print() << "  (5)  order=" << order << "  dst_x=" << dst_x_z[dst_k] << "  dst_x_p=" << dst_x_p[dst_k] << "  kl=" << kl << "  kr=" << kr << "  win_first_k=" << win_first_k << "  klast=" << klast << std::endl;
#endif
                amrex::Real dst_x;
                amrex::GpuArray<amrex::Real,2> src_x_sub;
                amrex::GpuArray<amrex::Real,2> src_y_sub;
                amrex::Real* src_x_sub_p = src_x_sub.data();
                amrex::Real* src_y_sub_p = src_y_sub.data();
                if (interp_on_pres) {
                    dst_x = dst_x_p[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_p[k]; }
                } else {
                    dst_x = dst_x_z[dst_k];
                    for (int k=win_first_k; k <= klast; k++) { src_x_sub_p[k-win_first_k] = src_x_z[k]; }
                }
                for (int k=win_first_k; k <= klast; k++) { src_y_sub_p[k-win_first_k] = src_y[k]; }
#ifndef AMREX_USE_GPU
                if (debug) {
                    amrex::Print() << "    src_x_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_x_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                    amrex::Print() << "    src_y_sub_p = [";
                    for (int k=0; k < ksize; k++) amrex::Print() << " " << src_y_sub_p[k];
                    amrex::Print() << "]" << std::endl;
                }
#endif
                dst_y[dst_k] = poly_interp(1, src_x_sub_p, src_y_sub_p, dst_x);
            }
        }
#ifndef AMREX_USE_GPU
        if (debug) amrex::Print() << "  dst_y[" << dst_k << "]=" << dst_y[dst_k] << std::endl;
#endif
    }
}

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
void
isothermal_pressure_at (const amrex::Real& z,
                   amrex::Real& p)
{
    p = p_0*std::exp(-GRAVITY_ACCEL*z/(amrex::Real(290.0)*R_d));
}

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
void
column_interp_metgrid (const bool& metsrc_use_below_surface,
                            const bool& metsrc_use_surface,
                            const bool& interp_on_pres,
                            const bool& metsrc_retain_surface,
                            const amrex::Real& metsrc_proximity,
                            const int& metsrc_interp_order,
                            const int& metsrc_force_surface_k,
                            const int& i,
                            const int& j,
                            const int& kmax,
                            const int& src_comp,
                            const int& dst_comp,
                            char field_kind,
                            char stagger,
                            const amrex::Array4<amrex::Real const>& src_z_full,
                            const amrex::Array4<amrex::Real const>& src_data_arr,
                            const amrex::Array4<amrex::Real const>& dst_z_full,
                            const amrex::Array4<amrex::Real>& dst_field_arr)
{
    int xlo_orig = amrex::lbound(amrex::Box(src_data_arr)).x;
    int xhi_orig = amrex::ubound(amrex::Box(src_data_arr)).x;
    int ylo_orig = amrex::lbound(amrex::Box(src_data_arr)).y;
    int yhi_orig = amrex::ubound(amrex::Box(src_data_arr)).y;
    int nlev_orig = amrex::ubound(amrex::Box(src_data_arr)).z + 1;
    int nlev_new  = kmax + 1;

    AMREX_ASSERT(nlev_orig <= METGRID_LEVEL_LIMIT);
    AMREX_ASSERT(nlev_new  <  METGRID_LEVEL_LIMIT);

    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> dst_z;
    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> dst_p;
    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> new_data;
    amrex::Real* dst_z_p = dst_z.data();
    amrex::Real* dst_p_p = dst_p.data();
    amrex::Real* dst_vals_p = new_data.data();
    for (int k=0; k < nlev_new; k++) {
        if (stagger == 'X') {
            dst_z_p[k] = fourth*(dst_z_full(i,j,k)+dst_z_full(i,j+1,k)+dst_z_full(i,j,k+1)+dst_z_full(i,j+1,k+1));
        } else if (stagger == 'Y') {
            dst_z_p[k] = fourth*(dst_z_full(i,j,k)+dst_z_full(i+1,j,k)+dst_z_full(i,j,k+1)+dst_z_full(i+1,j,k+1));
        } else if (stagger == 'M') {
            dst_z_p[k] = amrex::Real(0.125)*(dst_z_full(i,j,k  )+dst_z_full(i,j+1,k  )+dst_z_full(i+1,j,k  )+dst_z_full(i+1,j+1,k  )+
                              dst_z_full(i,j,k+1)+dst_z_full(i,j+1,k+1)+dst_z_full(i+1,j,k+1)+dst_z_full(i+1,j+1,k+1));
        }
        isothermal_pressure_at(dst_z_p[k], dst_p_p[k]);
    }

    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> src_z;
    amrex::Real* src_z_p = src_z.data();
    for (int k=0; k < nlev_orig; k++) {
        if (stagger == 'M') {
            src_z_p[k] = src_z_full(i,j,k);
        } else if (stagger == 'X') {
            if (i <= xlo_orig) {
                src_z_p[k] = src_z_full(i,j,k);
            } else if (i >= xhi_orig) {
                src_z_p[k] = src_z_full(xhi_orig-1,j,k);
            } else {
                src_z_p[k] = half_value*(src_z_full(i,j,k)+src_z_full(i-1,j,k));
            }
        } else if (stagger == 'Y') {
            if (j <= ylo_orig) {
                src_z_p[k] = src_z_full(i,j,k);
            } else if (j >= yhi_orig) {
                src_z_p[k] = src_z_full(i,yhi_orig-1,k);
            } else {
                src_z_p[k] = half_value*(src_z_full(i,j,k)+src_z_full(i,j-1,k));
            }
        }
    }

    amrex::GpuArray<int,METGRID_LEVEL_LIMIT> kmap;
    const bool z_desc_flag = (nlev_orig > 2) && (src_z_p[1] > src_z_p[nlev_orig-1]);
    kmap[0] = 0;
    for (int k=1; k < nlev_orig; k++) {
        kmap[k] = z_desc_flag ? nlev_orig - k : k;
    }
    if (z_desc_flag) {
        for (int k=1, kk=nlev_orig-1; k < kk; k++, kk--) {
            amrex::Real tmp = src_z_p[k]; src_z_p[k] = src_z_p[kk]; src_z_p[kk] = tmp;
        }
    }

    int k_above_surface = 0;
    for (int k=1; k < nlev_orig; k++) {
        if (src_z_p[k] > src_z_p[0]) {
            k_above_surface = k;
            break;
        }
    }

    int n_ordered;
    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> sorted_z;
    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> sorted_vals;
    amrex::Real* sorted_z_p = sorted_z.data();
    amrex::Real* sorted_vals_p = sorted_vals.data();
    if (k_above_surface > 1) {
        int count = 0;

        for (int k=1; k < k_above_surface; k++) {
            sorted_z_p[count] = src_z_p[k];
            sorted_vals_p[count] = src_data_arr(i,j,kmap[k],src_comp);
            count++;
        }

        amrex::Real Pu, Pl;
        isothermal_pressure_at(src_z_p[0], Pu);
        isothermal_pressure_at(sorted_z_p[count-1], Pl);
        if (Pl-Pu < metsrc_proximity) {
            count--;
        }

        sorted_z_p[count] = src_z_p[0];
        sorted_vals_p[count] = src_data_arr(i,j,0,src_comp);
        count++;

        int k_next = k_above_surface;
        if (metsrc_force_surface_k > 0) {
            for (int k=k_above_surface; k < nlev_orig; k++) {
                if (src_z_p[k] > dst_z_p[metsrc_force_surface_k-1]) {
                    k_next = k;
                    break;
                }
            }
        }

        isothermal_pressure_at(src_z_p[k_next], Pu);
        isothermal_pressure_at(sorted_z_p[count-1], Pl);
        if (Pl-Pu < metsrc_proximity) {
            k_next++;
        }

        for (int k=k_next; k < nlev_orig; k++) {
            sorted_z_p[count] = src_z_p[k];
            sorted_vals_p[count] = src_data_arr(i,j,kmap[k],src_comp);
            count++;
        }

        n_ordered = count;
    } else {

        sorted_z_p[0] = src_z_p[0];
        sorted_vals_p[0] = src_data_arr(i,j,0,src_comp);

        int count = 1;
        int k_next = count;
        if (metsrc_force_surface_k > 0) {
            for (int k=k_next; k < nlev_orig; k++) {
                if (src_z_p[k] > dst_z_p[metsrc_force_surface_k-1]) {
                    k_next = k;
                    break;
                }
            }
        }

        for (int k=k_next; k < nlev_orig; k++) {
            amrex::Real Pu, Pl;
            isothermal_pressure_at(src_z_p[k], Pu);
            isothermal_pressure_at(sorted_z_p[count-1], Pl);
            if (Pl-Pu < metsrc_proximity) {
                continue;
            }
            sorted_z_p[count] = src_z_p[k];
            sorted_vals_p[count] = src_data_arr(i,j,kmap[k],src_comp);
            count++;
        }
        n_ordered = count;
    }

    int win_first_k(0), klast(0);
    if (metsrc_use_below_surface && metsrc_use_surface) {
        win_first_k = 0;
        klast = n_ordered-1;
    } else if (metsrc_use_below_surface && !metsrc_use_surface) {
        int surf_idx = 0;
        for (int k=0; k < nlev_orig; k++) {
            if (sorted_z_p[k] == src_z_p[0]) {
                surf_idx = k;
                break;
            }
        }
        for (int k=surf_idx; k < nlev_orig-1; k++) {
            sorted_z_p[k] = sorted_z_p[k+1];
            sorted_vals_p[k] = sorted_vals_p[k+1];
        }
        win_first_k = 0;
        klast = n_ordered-2;
    } else if (!metsrc_use_below_surface && metsrc_use_surface) {
        int surf_idx = 0;
        for (int k=0; k < n_ordered; k++) {
            if (sorted_z_p[k] == src_z_p[0]) {
                surf_idx = k;
                break;
            }
        }
        win_first_k = surf_idx;
        klast = n_ordered-1;
    } else {
        amrex::Abort("preprocfiles initialization, !use_levels below_ground && !metsrc_use_surface");
    }



    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> sorted_pres;
    amrex::Real* sorted_pres_p = sorted_pres.data();
    for (int k=0; k < n_ordered; k++) {
        isothermal_pressure_at(sorted_z_p[k], sorted_pres_p[k]);
    }

    int kept_last = 0;
    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> kept_z;
    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> kept_p;
    amrex::GpuArray<amrex::Real,METGRID_LEVEL_LIMIT> kept_data;
    amrex::Real* kept_z_p = kept_z.data();
    amrex::Real* kept_p_p = kept_p.data();
    amrex::Real* kept_data_p = kept_data.data();
    kept_z_p[0] = sorted_z[win_first_k];
    kept_p_p[0] = sorted_pres[win_first_k];
    kept_data_p[0] = sorted_vals[win_first_k];
    for (int k=win_first_k+1; k <= klast; k++) {
        if ((kept_p_p[kept_last]-sorted_pres_p[k]) < metsrc_proximity) continue;
        kept_last++;
        kept_z_p[kept_last] = sorted_z_p[k];
        kept_p_p[kept_last] = sorted_pres_p[k];
        kept_data_p[kept_last] = sorted_vals_p[k];
    }

    poly_stencil_setup(field_kind,
                   interp_on_pres,
                   kept_last+1,
                   nlev_new,
                   metsrc_interp_order,
                   i,
                   j,
                   kept_z_p,
                   kept_p_p,
                   kept_data_p,
                   dst_z_p,
                   dst_p_p,
                   dst_vals_p);

    if (metsrc_retain_surface) new_data[0] = src_data_arr(i,j,0,src_comp);

    for (int k=0; k < nlev_new; k++) {
        dst_field_arr(i,j,k,dst_comp) = new_data[k];
    }

}

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
amrex::Real
column_interp_metgrid_linear (const int& i,
                                   const int& j,
                                   const int& k,
                                   char stagger,
                                   int src_comp,
                                   const amrex::Array4<amrex::Real const>& src_z,
                                   const amrex::Array4<amrex::Real const>& src_data_arr,
                                   const amrex::Array4<amrex::Real const>&  dst_z)
{
    int xhi_orig = amrex::ubound(amrex::Box(src_data_arr)).x;
    int yhi_orig = amrex::ubound(amrex::Box(src_data_arr)).y;
    int nlev_orig = amrex::ubound(amrex::Box(src_data_arr)).z + 1;

    amrex::Real z;
    if (stagger == 'X') {
        z = fourth*(dst_z(i,j,k)+dst_z(i,j+1,k)+dst_z(i,j,k+1)+dst_z(i,j+1,k+1));
    }
    else if (stagger == 'Y') {
        z = fourth*(dst_z(i,j,k)+dst_z(i+1,j,k)+dst_z(i,j,k+1)+dst_z(i+1,j,k+1));
    }
    else if (stagger == 'M') {
        z = amrex::Real(0.125)*(dst_z(i,j,k  )+dst_z(i,j+1,k  )+dst_z(i+1,j,k  )+dst_z(i+1,j+1,k  )+
                   dst_z(i,j,k+1)+dst_z(i,j+1,k+1)+dst_z(i+1,j,k+1)+dst_z(i+1,j+1,k+1));
    }

    amrex::Real z0 = std::numeric_limits<amrex::Real>::quiet_NaN();
    amrex::Real z1 = std::numeric_limits<amrex::Real>::quiet_NaN();
    int kabove   = -1;
    int kbelow0   = -1;
    amrex::Real dzabove =  amrex::Real(1.0e12);
    amrex::Real dzbelow0 = -amrex::Real(1.0e12);
    for (int kk = 0; kk < nlev_orig; kk++) {
        amrex::Real src_z_stag = zero;
        if (stagger == 'M') {
            src_z_stag = src_z(i,j,kk);
        }
        if (stagger == 'X') {
            if (i == 0) {
                src_z_stag = src_z(i,j,kk);
            }
            else if (i == xhi_orig) {
                src_z_stag = src_z(xhi_orig-1,j,kk);
            }
            else {
                src_z_stag = half_value*(src_z(i,j,kk)+src_z(i-1,j,kk));
            }
        }
        else if (stagger == 'Y') {
            if (j == 0) {
                src_z_stag = src_z(i,j,kk);
            }
            else if (j == yhi_orig) {
                src_z_stag = src_z(i,yhi_orig-1,kk);
            }
            else {
                src_z_stag = half_value*(src_z(i,j,kk)+src_z(i,j-1,kk));
            }
        }

        amrex::Real dz = z - src_z_stag;
        if ((dz < zero) && (dz > dzbelow0)) {
            dzbelow0 = dz;
            kbelow0  = kk;
            z1    = src_z_stag;
        }
        if ((dz >= zero) && (dz < dzabove)) {
            dzabove = dz;
            kabove  = kk;
            z0    = src_z_stag;
        }
    }

    if (kabove == -1) {
        z0 = z1;
        int kbelow1   = -1;
        amrex::Real dzbelow1 = -amrex::Real(1.0e12);
        for (int kk = 0; kk < nlev_orig; kk++) {
            amrex::Real src_z_stag = zero;
            if (stagger == 'M') {
                src_z_stag = src_z(i,j,kk);
            }
            else if (stagger == 'X') {
                if (i == 0) {
                    src_z_stag = src_z(i,j,kk);
                }
                else if (i == xhi_orig) {
                    src_z_stag = src_z(xhi_orig-1,j,kk);
                }
                else {
                    src_z_stag = half_value*(src_z(i,j,kk)+src_z(i-1,j,kk));
                }
            }
            else if (stagger == 'Y') {
                if (j == 0) {
                    src_z_stag = src_z(i,j,kk);
                }
                else if (j == yhi_orig) {
                    src_z_stag = src_z(i,yhi_orig-1,kk);
                }
                else {
                    src_z_stag = half_value*(src_z(i,j,kk)+src_z(i,j-1,kk));
                }
            }
            amrex::Real dz = z - src_z_stag;
            if ((dz < zero) && (dz > dzbelow1) && (kk != kbelow0)) {
                dzbelow1 = dz;
                kbelow1  = kk;
                z1    = src_z_stag;
            }
        }
        amrex::Real y0 = src_data_arr(i,j,kbelow0,src_comp);
        amrex::Real y1 = src_data_arr(i,j,kbelow1,src_comp);
        return ( y0-(y1-y0)/(z1-z0)*(z0-z) );

    } else if (kbelow0 == -1) {
        kbelow0 = kabove - 1;
        int kbelow1 = kabove;
        z1 = z0;
        if (stagger == 'M') {
            z0 = src_z(i,j,kbelow0);
        }
        else if (stagger == 'X') {
            if (i == 0) {
                z0 = src_z(i,j,kbelow0);
            }
            else if (i == xhi_orig) {
                z0 = src_z(xhi_orig-1,j,kbelow0);
            }
            else {
                z0 = half_value*(src_z(i,j,kbelow0)+src_z(i-1,j,kbelow0));
            }
        }
        else if (stagger == 'Y') {
            if (j == 0) {
                z0 = src_z(i,j,kbelow0);
            }
            else if (j == yhi_orig) {
                z0 = src_z(i,yhi_orig-1,kbelow0);
            }
            else {
                z0 = half_value*(src_z(i,j,kbelow0)+src_z(i,j-1,kbelow0));
            }
        }
        amrex::Real y0 = src_data_arr(i,j,kbelow0,src_comp);
        amrex::Real y1 = src_data_arr(i,j,kbelow1,src_comp);
        return ( y0+(y1-y0)/(z1-z0)*(z-z0) );
    } else {
        amrex::Real y0 = src_data_arr(i,j,kabove,src_comp);
        amrex::Real y1 = src_data_arr(i,j,kbelow0,src_comp);
        return ( y0+(y1-y0)/(z1-z0)*(z-z0) );

    }
}

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
void
relhum_to_mixrat (int i,
             int j,
             int k,
             const amrex::Array4<amrex::Real const>& relhum,
             const amrex::Array4<amrex::Real const>& temp,
             const amrex::Array4<amrex::Real const>& pres,
             int mix_src_slot,
             const amrex::Array4<amrex::Real>& mixrat)
{
    amrex::Real vapor_max_pres_limit = amrex::Real(10000.0);
    amrex::Real vapor_max_threshold   = amrex::Real(1.0e-5);
    amrex::Real vapor_max_clamp  = amrex::Real(3.0e-6);
    amrex::Real vapor_min_pres_limit = amrex::Real(110000.0);
    amrex::Real vapor_min_threshold   = amrex::Real(1.0e-6);
    amrex::Real vapor_min_clamp  = amrex::Real(1.0e-6);
    amrex::Real eps   = dry_over_vapor_r;
    amrex::Real esat_coef1  = amrex::Real(0.6112);
    amrex::Real esat_coef2  = amrex::Real(17.67);
    amrex::Real esat_coef3  = amrex::Real(29.65);
    amrex::Real esat_tref = amrex::Real(273.15);
    if (temp(i,j,k) != zero) {
        amrex::Real es=amrex::Real(0.01)*relhum(i,j,k)*esat_coef1*amrex::Real(10.0)*std::exp(esat_coef2*(temp(i,j,k)-esat_tref)/(temp(i,j,k)-esat_coef3));
        if (es >= pres(i,j,k)/amrex::Real(100.0)) {
            mixrat(i,j,k,mix_src_slot) = amrex::Math::powi<-6>(amrex::Real(10.0));
        }
        else {
            mixrat(i,j,k,mix_src_slot) = amrex::max(eps*es/(pres(i,j,k)/amrex::Real(100.0)-es), amrex::Real(1.0e-6));
        }
    }
    else {
        mixrat(i,j,k,mix_src_slot) = amrex::Real(1.0e-6);
    }
    if (pres(i,j,k) < vapor_max_pres_limit) {
        if (mixrat(i,j,k,mix_src_slot) > vapor_max_threshold) {
            mixrat(i,j,k,mix_src_slot) = vapor_max_clamp;
        }
    }
    if (pres(i,j,k) < vapor_min_pres_limit) {
        if (mixrat(i,j,k,mix_src_slot) < vapor_min_threshold) {
            mixrat(i,j,k,mix_src_slot) = vapor_min_clamp;
        }
    }
}
#endif
