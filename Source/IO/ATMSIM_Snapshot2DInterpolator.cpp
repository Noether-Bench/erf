#include "ATMSIM_Snapshot2DInterpolator.H"
#include "AtmSim_Plotfile2DFill.H"
#include "AtmSim_EarthRelativeWind.H"

#include <AMReX_Math.H>
#include <algorithm>
#include <cmath>
#include <sstream>

using namespace amrex;

namespace plotfile_slab
{

namespace atmsim_detail_Snapshot2DInterpolator {

struct EarthFrameWind
{
    Real east_wind = Real(0.0);
    Real north_wind = Real(0.0);
    Real w = Real(0.0);
};

struct GridRotation
{
    Real grid_angle_cos = Real(1.0);
    Real rot_sin_mf = Real(0.0);
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
GridRotation grid_rotation_at_cell (int i, int j,
                                        const Array4<const Real>& cos_rot_arr,
                                        const Array4<const Real>& sin_rot_arr,
                                        bool has_grid_rotation) noexcept
{
    if (!has_grid_rotation) {
        return {};
    }

    return {cos_rot_arr(i, j, 0), sin_rot_arr(i, j, 0)};
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
EarthFrameWind rotate_to_earth_wind (int i, int j, int k,
                                            const Array4<const Real>& wind_u_arr,
                                            const Array4<const Real>& wind_v_arr,
                                            const Array4<const Real>& vert_vel_arr,
                                            const Array4<const Real>& cos_rot_arr,
                                            const Array4<const Real>& sin_rot_arr,
                                            bool has_grid_rotation) noexcept
{
    const Real x_vel_cc = Real(0.5) * (wind_u_arr(i, j, k) + wind_u_arr(i + 1, j, k));
    const Real y_vel_cc = Real(0.5) * (wind_v_arr(i, j, k) + wind_v_arr(i, j + 1, k));
    const Real z_vel_cc = Real(0.5) * (vert_vel_arr(i, j, k) + vert_vel_arr(i, j, k + 1));

    const GridRotation rot = grid_rotation_at_cell(i, j, cos_rot_arr, sin_rot_arr,
                                                       has_grid_rotation);

    EarthFrameWind wind;
    atmsim_earth_wind::rotate_to_earth(x_vel_cc, y_vel_cc, rot.grid_angle_cos, rot.rot_sin_mf,
                                  wind.east_wind, wind.north_wind);
    wind.w = z_vel_cc;
    return wind;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real earth_wind_magnitude (const EarthFrameWind& wind) noexcept
{
    return atmsim_earth_wind::planar_wind_speed(wind.east_wind, wind.north_wind);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real wind_bearing_of (const EarthFrameWind& wind,
                                    Real no_data_value) noexcept
{
    return atmsim_earth_wind::wind_from_direction(wind.east_wind, wind.north_wind, no_data_value);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real select_wind_component (ProbedFieldID field_key,
                                 const EarthFrameWind& wind,
                                 Real no_data_value) noexcept
{
    switch (field_key) {
    case ProbedFieldID::WindEast:     return wind.east_wind;
    case ProbedFieldID::WindNorth:    return wind.north_wind;
    case ProbedFieldID::W:         return wind.w;
    case ProbedFieldID::WindMagnitude:  return earth_wind_magnitude(wind);
    case ProbedFieldID::WindBearing:    return wind_bearing_of(wind, no_data_value);
    default:                        break;
    }
    return Real(0.0);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
LevelBracket locate_level_bracket (ProbedCoordinate coordinate,
                                     Real target,
                                     int klo,
                                     int khi,
                                     int i, int j,
                                     const Array4<const Real>& cell_state_arr,
                                     const Array4<const Real>& height_cc_arr,
                                     const Array4<const Real>& height_nd_arr,
                                     const Array4<const Real>& surface_height_nd_arr,
                                     const Array4<const Real>& hse_pressure_arr,
                                     bool have_cc_heights,
                                     bool hse_pressure_enabled,
                                     const MoistureSlots& humid_indices) noexcept
{
    LevelBracket bracket;
    if (khi < klo) {
        return bracket;
    }

    auto level_coordinate = [=] AMREX_GPU_DEVICE (int kk) noexcept -> Real {
        if (coordinate == ProbedCoordinate::LevelIndex) {
            return static_cast<Real>(kk);
        }

        const auto field_key = (coordinate == ProbedCoordinate::HeightAboveSeaLevel)
            ? ProbedFieldID::HeightAboveSeaLevel
            : (coordinate == ProbedCoordinate::HeightAboveGround)
                ? ProbedFieldID::HeightAboveGround
                : ProbedFieldID::Pressure;
        return eval_field_at_cell(field_key, cell_state_arr, height_cc_arr, height_nd_arr, surface_height_nd_arr, hse_pressure_arr,
                                   have_cc_heights, hse_pressure_enabled, i, j, kk, humid_indices);
    };

    const Real c0 = level_coordinate(klo);
    if (target == c0) {
        bracket.klo = klo;
        bracket.khi = klo;
        bracket.found = true;
        return bracket;
    }

    Real lo = c0;
    for (int k = klo; k < khi; ++k) {
        const Real hi = level_coordinate(k + 1);
        if (target_between_coords(target, lo, hi)) {
            bracket.klo = k;
            bracket.khi = k + 1;
            bracket.found = true;
            return bracket;
        }
        lo = hi;
    }

    return bracket;
}

}
using namespace atmsim_detail_Snapshot2DInterpolator;

void
interpolate_level_component (MultiFab& dst,
                              int dst_comp,
                              const Diag2DOutputDescriptor& descriptor,
                              const MultiFab& cons,
                              const MultiFab* z_phys_center,
                              const MultiFab& z_phys_nd,
                              const MultiFab& z_surface_node,
                              bool have_cc_heights,
                              const MoistureSlots& humid_indices,
                              int klo,
                              int khi,
                              const WindSourceSet& sampled_wind_sources,
                              const MultiFab* hydrostatic_pressure,
                              const ImmersedSourceSet& immersed_inputs)
{
    const auto* sampled = descriptor.probed_level_meta ? &*descriptor.probed_level_meta : nullptr;
    if (sampled == nullptr) {
        set_component_value(dst, dst_comp, descriptor.no_data_value);
        return;
    }

    const auto* field_spec = lookup_field_spec(sampled->input_field);
    if (field_spec == nullptr) {
        Abort("Unknown sampled-level source field '" + sampled->input_field + "'");
    }

    const auto coordinate = parse_level_coordinate(sampled->vertical_info.type);
    const auto field_key = field_spec->id;
    const Real target = sampled->vertical_info.standard_value;
    const int target_level_k = static_cast<int>(std::nearbyint(target));
    const Real no_data_value = descriptor.no_data_value;
    const bool is_wind_quantity = probed_field_is_airflow(field_key);
    const bool is_immersed_diag = probed_field_is_immersed(field_key);
    const MultiFab* immersed_src_mf =
        (field_key == ProbedFieldID::TerrainImmersedMask) ? immersed_inputs.terrain_immersed_mask
        : (field_key == ProbedFieldID::IbEbalNFaces) ? immersed_inputs.ibebal_nfaces
        : (field_key == ProbedFieldID::IbEbalTSkin) ? immersed_inputs.ibebal_tskin
        : (field_key == ProbedFieldID::IbEbalH) ? immersed_inputs.ibebal_H : nullptr;
    if (is_immersed_diag && immersed_src_mf == nullptr) {
        set_component_value(dst, dst_comp, no_data_value);
        return;
    }
    const bool has_grid_rotation = (sampled_wind_sources.grid_angle_cos != nullptr) || (sampled_wind_sources.rot_sin_mf != nullptr);
    const bool hse_pressure_enabled = (hydrostatic_pressure != nullptr);

    if (is_wind_quantity) {
        if (sampled_wind_sources.xvel == nullptr || sampled_wind_sources.yvel == nullptr || sampled_wind_sources.zvel == nullptr) {
            Abort("Sampled-level wind field '" + sampled->input_field + "' requires xvel, yvel, and zvel sources");
        }
        if ((sampled_wind_sources.grid_angle_cos == nullptr) != (sampled_wind_sources.rot_sin_mf == nullptr)) {
            Abort("Sampled-level wind field '" + sampled->input_field + "' requires both grid_angle_cos and rot_sin_mf when rotation is supplied");
        }
    }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Box source_box = cons.boxArray()[mfi.index()];
        const int box_bottom_k = std::max(klo, source_box.smallEnd(2));
        const int box_top_k = std::min(khi, source_box.bigEnd(2));
        const auto& target_arr = dst.array(mfi);
        const auto& cell_state_arr = cons.const_array(mfi);
        const auto& immersed_field_arr = is_immersed_diag ? immersed_src_mf->const_array(mfi) : cell_state_arr;
        const auto& height_nd_arr = z_phys_nd.const_array(mfi);
        const auto& surface_height_nd_arr = z_surface_node.const_array(mfi);
        const auto& height_cc_arr = have_cc_heights && z_phys_center != nullptr
            ? z_phys_center->const_array(mfi)
            : cons.const_array(mfi);
        const auto& hse_pressure_arr = hse_pressure_enabled ? hydrostatic_pressure->const_array(mfi) : cons.const_array(mfi);
        const auto& wind_u_arr = is_wind_quantity ? sampled_wind_sources.xvel->const_array(mfi) : cons.const_array(mfi);
        const auto& wind_v_arr = is_wind_quantity ? sampled_wind_sources.yvel->const_array(mfi) : cons.const_array(mfi);
        const auto& vert_vel_arr = is_wind_quantity ? sampled_wind_sources.zvel->const_array(mfi) : cons.const_array(mfi);
        const auto& cos_rot_arr = has_grid_rotation ? sampled_wind_sources.grid_angle_cos->const_array(mfi) : cons.const_array(mfi);
        const auto& sin_rot_arr = has_grid_rotation ? sampled_wind_sources.rot_sin_mf->const_array(mfi) : cons.const_array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            if (coordinate == ProbedCoordinate::LevelIndex) {
                if (target_level_k < box_bottom_k || target_level_k > box_top_k) {
                    target_arr(i, j, k, dst_comp) = no_data_value;
                    return;
                }

                if (is_immersed_diag) {
                    target_arr(i, j, k, dst_comp) = immersed_field_arr(i, j, target_level_k);
                } else if (is_wind_quantity) {
                    const EarthFrameWind wind = rotate_to_earth_wind(
                        i, j, target_level_k, wind_u_arr, wind_v_arr, vert_vel_arr, cos_rot_arr, sin_rot_arr,
                        has_grid_rotation);
                    target_arr(i, j, k, dst_comp) = select_wind_component(field_key, wind, no_data_value);
                } else {
                    target_arr(i, j, k, dst_comp) =
                        eval_field_at_cell(field_key, cell_state_arr, height_cc_arr, height_nd_arr, surface_height_nd_arr, hse_pressure_arr,
                                            have_cc_heights, hse_pressure_enabled, i, j, target_level_k, humid_indices);
                }
                return;
            }

            const auto bracket = locate_level_bracket(coordinate, target, box_bottom_k, box_top_k, i, j,
                                                      cell_state_arr, height_cc_arr, height_nd_arr, surface_height_nd_arr, hse_pressure_arr,
                                                      have_cc_heights, hse_pressure_enabled, humid_indices);
            if (!bracket.found) {
                target_arr(i, j, k, dst_comp) = no_data_value;
                return;
            }

            const Real coord_lower =
                eval_field_at_cell((coordinate == ProbedCoordinate::HeightAboveSeaLevel)
                                        ? ProbedFieldID::HeightAboveSeaLevel
                                        : (coordinate == ProbedCoordinate::HeightAboveGround)
                                            ? ProbedFieldID::HeightAboveGround
                                            : ProbedFieldID::Pressure,
                                    cell_state_arr, height_cc_arr, height_nd_arr, surface_height_nd_arr, hse_pressure_arr,
                                    have_cc_heights, hse_pressure_enabled, i, j, bracket.klo, humid_indices);
            const Real coord_upper =
                eval_field_at_cell((coordinate == ProbedCoordinate::HeightAboveSeaLevel)
                                        ? ProbedFieldID::HeightAboveSeaLevel
                                        : (coordinate == ProbedCoordinate::HeightAboveGround)
                                            ? ProbedFieldID::HeightAboveGround
                                            : ProbedFieldID::Pressure,
                                    cell_state_arr, height_cc_arr, height_nd_arr, surface_height_nd_arr, hse_pressure_arr,
                                    have_cc_heights, hse_pressure_enabled, i, j, bracket.khi, humid_indices);
            if (is_immersed_diag) {
                const int closest_k = (bracket.klo == bracket.khi ||
                    amrex::Math::abs(target - coord_lower) <= amrex::Math::abs(target - coord_upper))
                    ? bracket.klo : bracket.khi;
                target_arr(i, j, k, dst_comp) = immersed_field_arr(i, j, closest_k);
            } else if (is_wind_quantity) {
                const EarthFrameWind wind_lower = rotate_to_earth_wind(
                    i, j, bracket.klo, wind_u_arr, wind_v_arr, vert_vel_arr, cos_rot_arr, sin_rot_arr,
                    has_grid_rotation);
                if (bracket.klo == bracket.khi) {
                    target_arr(i, j, k, dst_comp) = select_wind_component(field_key, wind_lower, no_data_value);
                    return;
                }

                const EarthFrameWind wind_upper = rotate_to_earth_wind(
                    i, j, bracket.khi, wind_u_arr, wind_v_arr, vert_vel_arr, cos_rot_arr, sin_rot_arr,
                    has_grid_rotation);
                EarthFrameWind wind_blended;
                wind_blended.east_wind = lerp_between(wind_lower.east_wind, wind_upper.east_wind, coord_lower, coord_upper, target);
                wind_blended.north_wind = lerp_between(wind_lower.north_wind, wind_upper.north_wind, coord_lower, coord_upper, target);
                wind_blended.w = lerp_between(wind_lower.w, wind_upper.w, coord_lower, coord_upper, target);
                target_arr(i, j, k, dst_comp) = select_wind_component(field_key, wind_blended, no_data_value);
            } else {
                const Real field_lower =
                    eval_field_at_cell(field_key, cell_state_arr, height_cc_arr, height_nd_arr, surface_height_nd_arr, hse_pressure_arr,
                                        have_cc_heights, hse_pressure_enabled, i, j, bracket.klo, humid_indices);
                if (bracket.klo == bracket.khi) {
                    target_arr(i, j, k, dst_comp) = field_lower;
                    return;
                }

                const Real field_upper =
                    eval_field_at_cell(field_key, cell_state_arr, height_cc_arr, height_nd_arr, surface_height_nd_arr, hse_pressure_arr,
                                        have_cc_heights, hse_pressure_enabled, i, j, bracket.khi, humid_indices);
                target_arr(i, j, k, dst_comp) =
                    lerp_between(field_lower, field_upper, coord_lower, coord_upper, target);
            }
        });
    }
}

}
