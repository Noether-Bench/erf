#include "ATMSIM_Snapshot2DCloudyPBL.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_ClosureConstants.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_HorizontalTiles.H"

#include <AMReX_Math.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <limits>

using namespace amrex;

namespace plotfile_slab {
namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool
liquid_theta_at_cell (int i, int j, int k,
                  const Array4<const Real>& cell_state_arr,
                  const Array4<const Real>& hse_pressure_arr,
                  bool hse_pressure_enabled,
                  const MoistureSlots& mi,
                  Real& liquid_theta_out) noexcept
{
    const Real rho = cell_state_arr(i, j, k, ConsDensity_comp);
    const Real masstheta = cell_state_arr(i, j, k, RhoPotTemp_comp);
    if (!Math::isfinite(rho) || rho <= zero || !Math::isfinite(masstheta)) {
        return false;
    }

    Real qv = zero;
    if (mi.qv >= 0) {
        const Real rho_vapor = cell_state_arr(i, j, k, mi.qv);
        if (!Math::isfinite(rho_vapor)) {
            return false;
        }
        qv = amrex::max(Real(zero), rho_vapor / rho);
    }

    Real qc = zero;
    if (mi.qc >= 0) {
        const Real rho_cloud_water = cell_state_arr(i, j, k, mi.qc);
        if (!Math::isfinite(rho_cloud_water)) {
            return false;
        }
        qc = amrex::max(Real(zero), rho_cloud_water / rho);
    }

    Real qi = zero;
    if (mi.qi >= 0) {
        const Real rho_cloud_ice = cell_state_arr(i, j, k, mi.qi);
        if (!Math::isfinite(rho_cloud_ice)) {
            return false;
        }
        qi = amrex::max(Real(zero), rho_cloud_ice / rho);
    }

    const Real pottemp = masstheta / rho;
    if (qc == zero && qi == zero) {
        liquid_theta_out = pottemp;
        return Math::isfinite(liquid_theta_out);
    }

    const Real pres = hse_pressure_enabled
        ? hse_pressure_arr(i, j, k)
        : getPressureFromRhoTheta(masstheta, qv);
    if (!Math::isfinite(pres) || pres <= zero) {
        return false;
    }

    const Real pressure_ratio_pow = getExnerFromPressure(pres, dry_r_over_spheat);
    if (!Math::isfinite(pressure_ratio_pow) || pressure_ratio_pow <= Real(1.0e-12)) {
        return false;
    }

    const Real L_s = L_v + sgs_pbl::constants::latent_heat_fusion();
    liquid_theta_out = pottemp - (L_v * qc + L_s * qi) / (dry_spheat * pressure_ratio_pow);
    return Math::isfinite(liquid_theta_out);
}

}

std::string
cloudy_pbl_settings_error (const CloudyPBLSettings& parameters)
{
    if (!std::isfinite(parameters.inversion_base_z) || parameters.inversion_base_z < zero) {
        return "sim.plot2d.cloudy_pbl.inversion_base_z must be finite and nonnegative";
    }
    if (!std::isfinite(parameters.inversion_top_z) || parameters.inversion_top_z <= parameters.inversion_base_z) {
        return "sim.plot2d.cloudy_pbl.inversion_top_z must be finite and greater than inversion_base_z";
    }
    if (!std::isfinite(parameters.inversion_grad_floor) || parameters.inversion_grad_floor < zero) {
        return "sim.plot2d.cloudy_pbl.inversion_grad_floor must be finite and nonnegative";
    }
    if (!std::isfinite(parameters.tke_cutoff_from_max) || parameters.tke_cutoff_from_max <= zero) {
        return "sim.plot2d.cloudy_pbl.tke_cutoff_from_max must be finite and positive";
    }
    if (!std::isfinite(parameters.tke_search_top_z) || parameters.tke_search_top_z <= zero) {
        return "sim.plot2d.cloudy_pbl.tke_search_top_z must be finite and positive";
    }
    if (!std::isfinite(parameters.cloud_mixing_floor) || parameters.cloud_mixing_floor <= zero) {
        return "sim.plot2d.cloudy_pbl.cloud_mixing_floor must be finite and positive";
    }
    return {};
}

CloudyPBLSettings
read_cloudy_layer_params ()
{
    CloudyPBLSettings parameters;
    ParmParse pp("sim.plot2d.cloudy_pbl");
    pp.query("inversion_base_z", parameters.inversion_base_z);
    pp.query("inversion_top_z", parameters.inversion_top_z);
    pp.query("inversion_grad_floor", parameters.inversion_grad_floor);
    pp.query("tke_cutoff_from_max", parameters.tke_cutoff_from_max);
    pp.query("tke_search_top_z", parameters.tke_search_top_z);
    pp.query("cloud_mixing_floor", parameters.cloud_mixing_floor);
    const auto error = cloudy_pbl_settings_error(parameters);
    if (!error.empty()) {
        Abort(error);
    }
    return parameters;
}

void
report_cloudy_pbl_params (const CloudyPBLSettings& parameters)
{
    amrex::Print output;
    output.SetPrecision(std::numeric_limits<Real>::max_digits10);
    output << "Plot2D condensate_present PBL: inversion_base_z=" << parameters.inversion_base_z
           << " inversion_top_z=" << parameters.inversion_top_z
           << " inversion_grad_floor=" << parameters.inversion_grad_floor
           << " tke_cutoff_from_max=" << parameters.tke_cutoff_from_max
           << " tke_search_top_z=" << parameters.tke_search_top_z
           << " cloud_mixing_floor=" << parameters.cloud_mixing_floor << "\n";
}

bool
pblh_tke_supported (const SolverSettings& solver_config) noexcept
{
    for (const auto& tc : solver_config.turbSettings) {
        if (tc.has_tke_field) {
            return true;
        }
    }
    return false;
}

bool
cloud_heights_supported (const MoistureSlots& indices) noexcept
{
    return (indices.qc >= 0) || (indices.qi >= 0);
}

void
compute_cloudy_pbl (MultiFab& dst,
                 int inversion_height_comp,
                 int pbl_height_tke_comp,
                 int cloud_ceiling_comp,
                 int cloud_floor_comp,
                 const MultiFab& cons,
                 const MultiFab& z_phys_nd,
                 const MultiFab& z_surface_node,
                 const MoistureSlots& indices,
                 const CloudyPBLSettings& parameters,
                 int klo,
                 int khi,
                 const MultiFab* hydrostatic_pressure)
{
    if (inversion_height_comp < 0 && pbl_height_tke_comp < 0 &&
        cloud_ceiling_comp < 0 && cloud_floor_comp < 0) {
        return;
    }

    const auto error = cloudy_pbl_settings_error(parameters);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error);
    AMREX_ALWAYS_ASSERT(inversion_height_comp < dst.nComp());
    AMREX_ALWAYS_ASSERT(pbl_height_tke_comp < dst.nComp());
    AMREX_ALWAYS_ASSERT(cloud_ceiling_comp < dst.nComp());
    AMREX_ALWAYS_ASSERT(cloud_floor_comp < dst.nComp());

    const bool want_inversion = (inversion_height_comp >= 0);
    const bool has_tke_diff = (cons.nComp() > RhoTurbEnergy_comp);
    const bool want_tke_height = (pbl_height_tke_comp >= 0) && has_tke_diff;
    const bool clouds_supported = cloud_heights_supported(indices);
    const bool want_cloud_heights = (cloud_ceiling_comp >= 0 || cloud_floor_comp >= 0) && clouds_supported;

    if (pbl_height_tke_comp >= 0 && !has_tke_diff) {
        dst.setVal(cloudy_pbl_nodata, pbl_height_tke_comp, 1, 0);
    }
    if (!clouds_supported) {
        if (cloud_ceiling_comp >= 0) {
            dst.setVal(cloudy_pbl_nodata, cloud_ceiling_comp, 1, 0);
        }
        if (cloud_floor_comp >= 0) {
            dst.setVal(cloudy_pbl_nodata, cloud_floor_comp, 1, 0);
        }
    }
    if (!want_inversion && !want_tke_height && !want_cloud_heights) {
        return;
    }

    const bool hse_pressure_enabled = (hydrostatic_pressure != nullptr);
    const Real inversion_base_z = parameters.inversion_base_z;
    const Real inversion_top_z = parameters.inversion_top_z;
    const Real inversion_grad_floor = parameters.inversion_grad_floor;
    const Real tke_cutoff_from_max = parameters.tke_cutoff_from_max;
    const Real tke_search_top_z = parameters.tke_search_top_z;
    const Real cloud_mixing_floor = parameters.cloud_mixing_floor;

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TileXYOnly()); mfi.isValid(); ++mfi) {
        const Box& plane_tile_box = mfi.tilebox();
        const auto target_arr = dst.array(mfi);
        const auto cell_state_arr = cons.const_array(mfi);
        const auto z_node_arr = z_phys_nd.const_array(mfi);
        const auto surface_height_arr = z_surface_node.const_array(mfi);
        const auto hse_pressure_arr = hse_pressure_enabled
            ? hydrostatic_pressure->const_array(mfi)
            : Array4<const Real>{};

        ParallelFor(plane_tile_box, [=] AMREX_GPU_DEVICE(int i, int j, int k_dst) noexcept {
            if (want_inversion) {
                Real peak_gradient = inversion_grad_floor;
                Real peak_height = cloudy_pbl_nodata;
                bool inversion_found = false;
                bool inversion_valid = (khi > klo);

                Real prev_height = zero;
                Real liquid_theta_prev = zero;
                if (inversion_valid) {
                    prev_height = Compute_AGL_AtCellCenter(i, j, klo, surface_height_arr, z_node_arr);
                    inversion_valid = Math::isfinite(prev_height) &&
                             liquid_theta_at_cell(i, j, klo, cell_state_arr, hse_pressure_arr,
                                              hse_pressure_enabled, indices, liquid_theta_prev);
                }

                for (int k = klo; k < khi && inversion_valid; ++k) {
                    const Real z_center_up = Compute_AGL_AtCellCenter(i, j, k + 1, surface_height_arr, z_node_arr);
                    Real liquid_theta_next = zero;
                    if (!Math::isfinite(z_center_up) ||
                        !liquid_theta_at_cell(i, j, k + 1, cell_state_arr, hse_pressure_arr,
                                          hse_pressure_enabled, indices, liquid_theta_next)) {
                        inversion_valid = false;
                        break;
                    }
                    const Real dz = z_center_up - prev_height;
                    if (!(dz > zero)) {
                        inversion_valid = false;
                        break;
                    }
                    const Real z_midpoint = Real(0.5) * (prev_height + z_center_up);
                    if (z_midpoint >= inversion_base_z && z_midpoint <= inversion_top_z) {
                        const Real grad = (liquid_theta_next - liquid_theta_prev) / dz;
                        if (grad > peak_gradient) {
                            peak_gradient = grad;
                            peak_height = z_midpoint;
                            inversion_found = true;
                        }
                    }
                    prev_height = z_center_up;
                    liquid_theta_prev = liquid_theta_next;
                }

                target_arr(i, j, k_dst, inversion_height_comp) =
                    (inversion_valid && inversion_found) ? peak_height : cloudy_pbl_nodata;
            }

            if (want_tke_height) {
                Real z_tke_val = cloudy_pbl_nodata;
                bool tke_valid = (khi >= klo);
                bool tke_height_found = false;
                Real z_upper = zero;
                Real tke_upper = zero;
                bool have_upper_sample = false;

                for (int k = khi; k >= klo && tke_valid; --k) {
                    const Real rho = cell_state_arr(i, j, k, ConsDensity_comp);
                    const Real rho_tke = cell_state_arr(i, j, k, RhoTurbEnergy_comp);
                    const Real z_k = Compute_AGL_AtCellCenter(i, j, k, surface_height_arr, z_node_arr);
                    if (!Math::isfinite(rho) || rho <= zero ||
                        !Math::isfinite(rho_tke) || !Math::isfinite(z_k)) {
                        tke_valid = false;
                        break;
                    }
                    if (!tke_height_found) {
                        const Real tke_level = rho_tke / rho;
                        if (z_k <= tke_search_top_z && tke_level >= tke_cutoff_from_max) {
                            if (have_upper_sample && tke_upper < tke_cutoff_from_max &&
                                tke_level > tke_upper && z_upper > z_k) {
                                z_tke_val = z_k + (tke_level - tke_cutoff_from_max) / (tke_level - tke_upper) *
                                              (z_upper - z_k);
                            } else {
                                z_tke_val = z_k;
                            }
                            if (!Math::isfinite(z_tke_val)) {
                                tke_valid = false;
                                break;
                            }
                            tke_height_found = true;
                        }
                        z_upper = z_k;
                        tke_upper = tke_level;
                        have_upper_sample = true;
                    }
                }

                target_arr(i, j, k_dst, pbl_height_tke_comp) =
                    (tke_valid && tke_height_found) ? z_tke_val : cloudy_pbl_nodata;
            }

            if (want_cloud_heights) {
                Real z_base_val = cloudy_pbl_nodata;
                Real z_top_val = cloudy_pbl_nodata;
                bool cloud_base_found = false;
                bool cloud_column_valid = (khi >= klo);

                for (int k = klo; k <= khi && cloud_column_valid; ++k) {
                    const Real rho = cell_state_arr(i, j, k, ConsDensity_comp);
                    const Real z_k = Compute_AGL_AtCellCenter(i, j, k, surface_height_arr, z_node_arr);
                    if (!Math::isfinite(rho) || rho <= zero || !Math::isfinite(z_k)) {
                        cloud_column_valid = false;
                        break;
                    }
                    Real cloud_condensate = zero;
                    if (indices.qc >= 0) {
                        const Real rho_cloud_water = cell_state_arr(i, j, k, indices.qc);
                        if (!Math::isfinite(rho_cloud_water)) {
                            cloud_column_valid = false;
                            break;
                        }
                        cloud_condensate += amrex::max(Real(zero), rho_cloud_water / rho);
                    }
                    if (indices.qi >= 0) {
                        const Real rho_cloud_ice = cell_state_arr(i, j, k, indices.qi);
                        if (!Math::isfinite(rho_cloud_ice)) {
                            cloud_column_valid = false;
                            break;
                        }
                        cloud_condensate += amrex::max(Real(zero), rho_cloud_ice / rho);
                    }
                    if (cloud_condensate >= cloud_mixing_floor) {
                        if (!cloud_base_found) {
                            z_base_val = z_k;
                            cloud_base_found = true;
                        }
                        z_top_val = z_k;
                    }
                }

                if (cloud_ceiling_comp >= 0) {
                    target_arr(i, j, k_dst, cloud_ceiling_comp) =
                        (cloud_column_valid && cloud_base_found) ? z_top_val : cloudy_pbl_nodata;
                }
                if (cloud_floor_comp >= 0) {
                    target_arr(i, j, k_dst, cloud_floor_comp) =
                        (cloud_column_valid && cloud_base_found) ? z_base_val : cloudy_pbl_nodata;
                }
            }
        });
    }
}

}
