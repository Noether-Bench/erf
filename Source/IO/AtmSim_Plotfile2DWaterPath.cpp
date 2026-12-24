#include "AtmSim_Plotfile2DWaterPath.H"
#include "ATMSIM_Diag2DPrecip.H"
#include "ATMSIM_Snapshot2DCloudOptics.H"
#include "ATMSIM_Snapshot2DCloudyPBL.H"
#include "ATMSIM_HorizontalTiles.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParmParse.H>

#include <algorithm>

#include "AtmSim_IndexMap.H"

using namespace amrex;

namespace plotfile_slab
{

namespace
{

struct CondensedPathSpec
{
    DiagnosticKey id;
    const char* name;
};

constexpr amrex::GpuArray<CondensedPathSpec, MaxCondensedPathSlots> condensed_path_table{{
    {DiagnosticKey::ColumnCloudLiquidMass, "integrated_qc"},
    {DiagnosticKey::ColumnCloudIceMass, "integrated_qi"},
    {DiagnosticKey::ColumnRainMass, "integrated_qr"},
    {DiagnosticKey::ColumnSnowMass, "integrated_qs"},
    {DiagnosticKey::ColumnGraupelMass, "integrated_qg"},
}};

int moist_comp_for (DiagnosticKey id, const MoistureSlots& humid_indices) noexcept
{
    switch (id) {
    case DiagnosticKey::ColumnCloudLiquidMass: return humid_indices.qc;
    case DiagnosticKey::ColumnCloudIceMass: return humid_indices.qi;
    case DiagnosticKey::ColumnRainMass: return humid_indices.qr;
    case DiagnosticKey::ColumnSnowMass: return humid_indices.qs;
    case DiagnosticKey::ColumnGraupelMass: return humid_indices.qg;
    default:                         return -1;
    }
}

}

bool
is_condensed_path (DiagnosticKey id) noexcept
{
    switch (id) {
    case DiagnosticKey::ColumnCloudLiquidMass:
    case DiagnosticKey::ColumnCloudIceMass:
    case DiagnosticKey::ColumnRainMass:
    case DiagnosticKey::ColumnSnowMass:
    case DiagnosticKey::ColumnGraupelMass:
        return true;
    default:
        return false;
    }
}

amrex::Vector<CondensedPathDiag>
active_condensed_path_diags (const SolverSettings& solver_config)
{
    amrex::Vector<CondensedPathDiag> descriptors;
    descriptors.reserve(MaxCondensedPathSlots);

    for (const auto& spec : condensed_path_table) {
        const int source_slot = moist_comp_for(spec.id, solver_config.humid_indices);
        if (source_slot >= 0) {
            descriptors.push_back({spec.id, spec.name, source_slot});
        }
    }

    return descriptors;
}

bool
is_condensed_path_label (const std::string& name)
{
    const auto* descriptor = lookup_diagnostic(name);
    return descriptor && is_condensed_path(descriptor->id);
}

bool land_model_active (const SolverSettings& solver_config) noexcept
{
    amrex::ignore_unused(solver_config);
    return false;
}

bool is_land_feed_field (DiagnosticKey id) noexcept
{
    switch (id) {
    case DiagnosticKey::LandSurfaceRadiativeTemperature:
    case DiagnosticKey::LandSurfaceBulkEmissivity:
    case DiagnosticKey::LandSurfaceDirectVisAlbedo:
    case DiagnosticKey::LandSurfaceDirectNirAlbedo:
    case DiagnosticKey::LandSurfaceDiffuseVisAlbedo:
    case DiagnosticKey::LandSurfaceDiffuseNirAlbedo:
    case DiagnosticKey::LandSurfaceZenithCosine:
    case DiagnosticKey::LandSurfaceShortwaveDown:
    case DiagnosticKey::LandSurfaceShortwaveDirectVisDown:
    case DiagnosticKey::LandSurfaceShortwaveDirectNirDown:
    case DiagnosticKey::LandSurfaceShortwaveDiffuseVisDown:
    case DiagnosticKey::LandSurfaceShortwaveDiffuseNirDown:
    case DiagnosticKey::LandSurfaceLongwaveDown:
    case DiagnosticKey::LandSurfaceGroundOrSnowFlux:
    case DiagnosticKey::LandSurfaceNetLongwaveUp:
    case DiagnosticKey::LandSurfaceCanopyAbsorbedSolar:
    case DiagnosticKey::LandSurfaceGroundAbsorbedSolar:
    case DiagnosticKey::LandSurfaceBroadbandAlbedo:
    case DiagnosticKey::LandSurfaceSurfaceRunoff:
    case DiagnosticKey::LandSurfaceSubsurfaceRunoff:
    case DiagnosticKey::LandSurfaceSnowWaterEquivalent:
    case DiagnosticKey::LandSurfaceSnowDepth:
    case DiagnosticKey::LandSurfaceVegetatedTemperature2m:
    case DiagnosticKey::LandSurfaceBareTemperature2m:
    case DiagnosticKey::LandSurfaceVegetatedVaporMixingRatio2m:
    case DiagnosticKey::LandSurfaceBareVaporMixingRatio2m:
    case DiagnosticKey::LandSurfaceVegetationFraction:
        return true;
    default:
        return false;
    }
}

bool land_list_has_name (const amrex::Vector<std::string>& lsm_active_field_names,
                          const char* name)
{
    return std::find(lsm_active_field_names.begin(), lsm_active_field_names.end(), name) !=
           lsm_active_field_names.end();
}

bool is_terrain_shade_field (DiagnosticKey id) noexcept
{
    switch (id) {
    case DiagnosticKey::TerrainShadow:
    case DiagnosticKey::ReliefDirectFactor:
    case DiagnosticKey::ImmersedDirectFactor:
    case DiagnosticKey::GroundDirectFactor:
    case DiagnosticKey::TerrainCosIncidence:
    case DiagnosticKey::PreShadingShortwaveDown:
    case DiagnosticKey::TerrainShadedShortwaveDown:
    case DiagnosticKey::BuildingShadedShortwaveDown:
    case DiagnosticKey::CombinedShadedShortwaveDown:
        return true;
    default:
        return false;
    }
}

amrex::Vector<std::string>
offered_diag_names (const SolverSettings& solver_config)
{
    return offered_diag_names(solver_config, true);
}

amrex::Vector<std::string>
offered_diag_names (const SolverSettings& solver_config,
                            bool has_sfc_layer_model)
{
    return offered_diag_names(solver_config, has_sfc_layer_model,
                                      amrex::Vector<std::string>{});
}

amrex::Vector<std::string>
offered_diag_names (const SolverSettings& solver_config,
                            bool has_sfc_layer_model,
                            const amrex::Vector<std::string>& lsm_active_field_names)
{
    amrex::Vector<std::string> names;
    names.reserve(registered_diagnostics().size());
    const bool land_model_on = land_model_active(solver_config);
    const bool vapor_on = solver_config.moist_physics_kind != MoistureScheme::None;

    for (const auto& descriptor : registered_diagnostics()) {
        if (is_terrain_shade_field(descriptor.id) &&
            !solver_config.topoShadeSettings.active()) {
            continue;
        }
        if ((descriptor.id == DiagnosticKey::ImmersedBlocked ||
             descriptor.id == DiagnosticKey::ImmersedDirectFactor ||
             descriptor.id == DiagnosticKey::BuildingShadedShortwaveDown) &&
            !solver_config.topoShadeSettings.building_shading_enabled) {
            continue;
        }
        if (descriptor.id == DiagnosticKey::ObstacleHeights &&
            solver_config.buildings_repr_type != BuildingTreatment::BodyForcing) {
            continue;
        }
        if (is_land_feed_field(descriptor.id) &&
            ((!lsm_active_field_names.empty() &&
              !land_list_has_name(lsm_active_field_names, descriptor.name)) ||
             (lsm_active_field_names.empty() && !land_model_on))) {
            continue;
        }
        if (descriptor.category == DiagnosticGroup::LowLevel) {
            if (land_model_on || has_sfc_layer_model) {
                if (descriptor.id != DiagnosticKey::ScreenVaporMixRatio || vapor_on) {
                    names.push_back(descriptor.name);
                }
            }
            continue;
        }
        if ((descriptor.id == DiagnosticKey::CloudShortwaveOpticalDepth ||
             descriptor.id == DiagnosticKey::CloudReflectanceProxy) &&
            !cloud_optics_supported(solver_config.humid_indices)) {
            continue;
        }
        if (descriptor.id == DiagnosticKey::BoundaryLayerHeightFromTke &&
            !pblh_tke_supported(solver_config)) {
            continue;
        }
        if ((descriptor.id == DiagnosticKey::CloudTopAltitude ||
             descriptor.id == DiagnosticKey::CloudBaseAltitude) &&
            !cloud_heights_supported(solver_config.humid_indices)) {
            continue;
        }
        if (is_condensed_path(descriptor.id)) {
            if (moist_comp_for(descriptor.id, solver_config.humid_indices) >= 0) {
                names.push_back(descriptor.name);
            }
            continue;
        }

        if (is_precip_accum_id(descriptor.id)) {
            if (precip_accum_supported(descriptor.id, solver_config.humid_indices)) {
                names.push_back(descriptor.name);
            }
            continue;
        }

        names.push_back(descriptor.name);
    }

    if (land_model_on || !lsm_active_field_names.empty()) {
        amrex::ParmParse pp("sim");
        int soil_layer_total = 4;
        const auto soil_layer_names = lsm_active_field_names.empty()
            ? (pp.queryAdd("lsm_nsoil", soil_layer_total), soil_layer_diagnostic_names(soil_layer_total))
            : soil_layer_diagnostic_names(lsm_active_field_names);
        names.insert(names.end(), soil_layer_names.begin(), soil_layer_names.end());
    }

    return names;
}

CondensedPathPlan
pick_condensate_path_comps (const amrex::Vector<std::string>& plot_var_list,
                                          const SolverSettings& solver_config)
{
    CondensedPathPlan selected;

    for (int dst_comp = 0; dst_comp < static_cast<int>(plot_var_list.size()); ++dst_comp) {
        const auto* descriptor = lookup_diagnostic(plot_var_list[dst_comp]);
        if (!descriptor || !is_condensed_path(descriptor->id)) {
            continue;
        }

        const int src_comp = moist_comp_for(descriptor->id, solver_config.humid_indices);
        if (src_comp < 0) {
            continue;
        }

        selected.dst_comp[selected.n] = dst_comp;
        selected.src_comp[selected.n] = src_comp;
        ++selected.n;
    }

    return selected;
}

void
fill_condensed_paths (MultiFab& dst,
                            const MultiFab& cons,
                            const CondensedPathPlan& selected,
                            const Geometry& geom,
                            const MultiFab& detJ)
{
    if (selected.n == 0) {
        return;
    }

    AMREX_ALWAYS_ASSERT(selected.n >= 0);
    AMREX_ALWAYS_ASSERT(selected.n <= MaxCondensedPathSlots);
    for (int n = 0; n < selected.n; ++n) {
        AMREX_ALWAYS_ASSERT(selected.dst_comp[n] >= 0);
        AMREX_ALWAYS_ASSERT(selected.dst_comp[n] < dst.nComp());
        AMREX_ALWAYS_ASSERT(selected.src_comp[n] >= 0);
        AMREX_ALWAYS_ASSERT(selected.src_comp[n] < cons.nComp());
    }

    for (int n = 0; n < selected.n; ++n) {
        dst.setVal(0., selected.dst_comp[n], 1, 0);
    }

    const auto& dx = geom.CellSizeArray();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TileXYOnly()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto target_arr = dst.array(mfi);
        const auto src_cell_view = cons.const_array(mfi);

        if (SolverSettings::grid_kind == MeshType::UniformSpacing) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                for (int n = 0; n < selected.n; ++n) {
                    amrex::HostDevice::Atomic::Add(
                        &target_arr(i, j, 0, selected.dst_comp[n]),
                        src_cell_view(i, j, k, selected.src_comp[n]));
                }
            });
        } else {
            const auto& jac_arr = detJ.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::Real metric = jac_arr(i, j, k);
                for (int n = 0; n < selected.n; ++n) {
                    amrex::HostDevice::Atomic::Add(
                        &target_arr(i, j, 0, selected.dst_comp[n]),
                        src_cell_view(i, j, k, selected.src_comp[n]) * metric);
                }
            });
        }
    }

    for (int n = 0; n < selected.n; ++n) {
        dst.mult(dx[2], selected.dst_comp[n], 1, 0);
    }
}

}
