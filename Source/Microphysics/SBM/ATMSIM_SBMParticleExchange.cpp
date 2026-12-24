#include "ATMSIM_SBMParticleExchange.H"
#include "ATMSIM_SBMPortableSignature.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_TerrainRateBounds.H"

#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>
#include <sstream>

namespace atmsim_sbm {

const char*
particle_exchange_name (const ParticleExchangePolicy policy) noexcept
{
    switch (policy) {
    case ParticleExchangePolicy::None: return "None";
    case ParticleExchangePolicy::FixedDiffusivity: return "FixedDiffusivity";
    case ParticleExchangePolicy::HostTracer: return "HostTracer";
    }
    return "Unknown";
}

bool
parse_particle_exchange_policy (const std::string& name, ParticleExchangePolicy& policy)
{
    for (const auto candidate : {ParticleExchangePolicy::None,
                                 ParticleExchangePolicy::FixedDiffusivity,
                                 ParticleExchangePolicy::HostTracer}) {
        if (name == particle_exchange_name(candidate)) {
            policy = candidate;
            return true;
        }
    }
    return false;
}

std::string
ParticleExchangeConfig::identity () const
{
    switch (policy) {
    case ParticleExchangePolicy::None:
        return "particle-mixing=none-v1";
    case ParticleExchangePolicy::FixedDiffusivity:
        return "particle-mixing=constant-reference-v1[kh=" + portable_real(horizontal_diffusivity) +
               ",kv=" + portable_real(vertical_diffusivity) + "]";
    case ParticleExchangePolicy::HostTracer:
        return "particle-mixing=host-passive-scalar-v1[Tracer_h,Tracer_v]";
    }
    return "particle-mixing=unknown";
}

bool
validate_particle_exchange_config (const ParticleExchangeConfig& config, std::string& reason)
{
    reason.clear();
    if (config.policy == ParticleExchangePolicy::FixedDiffusivity) {
        for (const amrex::Real value : {config.horizontal_diffusivity, config.vertical_diffusivity}) {
            if (!(std::isfinite(value) && value >= amrex::Real(0.0))) {
                reason = "FixedDiffusivity tail_mix_coeffs must be finite and nonnegative";
                return false;
            }
        }
        return true;
    }
    if (config.horizontal_diffusivity != amrex::Real(0.0) || config.vertical_diffusivity != amrex::Real(0.0)) {
        reason = std::string("reference tail_mix_coeffs apply only to FixedDiffusivity, not ") +
                 particle_exchange_name(config.policy);
        return false;
    }
    return true;
}

bool
parse_mixing_settings (const std::string& name,
                             const amrex::Real horizontal_diffusivity,
                             const amrex::Real vertical_diffusivity,
                             ParticleExchangeConfig& config,
                             std::string& reason)
{
    reason.clear();
    config = {};
    if (!parse_particle_exchange_policy(name, config.policy)) {
        reason = "sim.collect_mixing_settings must be None, FixedDiffusivity or "
                 "HostTracer, not '" + name + "'";
        return false;
    }
    config.horizontal_diffusivity = horizontal_diffusivity;
    config.vertical_diffusivity = vertical_diffusivity;
    if (!validate_particle_exchange_config(config, reason)) {
        reason = "sim.collect_mixing_settings: " + reason;
        return false;
    }
    return true;
}

bool
check_mixing_on_host (const ParticleExchangeConfig& config,
                               const std::vector<TurbulenceConfig>& turbulence,
                               const TransportCoeffMode molecular,
                               const MeshType mesh,
                               std::string& reason)
{
    return check_mixing_on_host(config, turbulence, molecular, mesh, false, reason);
}

bool
check_mixing_on_host (const ParticleExchangeConfig& config,
                               const std::vector<TurbulenceConfig>& turbulence,
                               const TransportCoeffMode molecular,
                               const MeshType mesh,
                               const bool terrain_check_enabled,
                               std::string& reason)
{
    if (!validate_particle_exchange_config(config, reason)) { return false; }
    const std::string policy = particle_exchange_name(config.policy);
    if (molecular != TransportCoeffMode::None) {
        reason = "SBM does not support molecular diffusion (sim.transport_coeff_mode must be "
                 "None): particle molecular diffusion is zero, and molecular vap_transfer "
                 "diffusion has not been qualified with SBM";
        return false;
    }
    for (std::size_t lev = 0; lev < turbulence.size(); ++lev) {
        const TurbulenceConfig& level_turbulence = turbulence[lev];
        const std::string level_suffix = " (level " + std::to_string(lev) + ")";
        if (level_turbulence.pbl_scheme != LayerScheme::None) {
            reason = "SBM does not support a PBL closure (sim.pbl_scheme = " +
                     amrex::getEnumNameString(level_turbulence.pbl_scheme) + level_suffix +
                     "): ATMSIM's PBL schemes other than LEGACY_CLOSURE_PBL set the humidity_in eddy "
                     "soil_vapor_diffusivity but not the passive-scalar one particles use, and "
                     "several add nonlocal transport a local coefficient does not represent";
            return false;
        }
        if (level_turbulence.rans_model != ClosureType::None) {
            reason = "SBM does not support a RANS closure (sim.rans_model)" + level_suffix;
            return false;
        }
        if (config.policy == ParticleExchangePolicy::HostTracer) {
            if (level_turbulence.large_eddy_model != SubgridType::StrainEddy && level_turbulence.large_eddy_model != SubgridType::SubgridTke) {
                reason = "SBM particle mixing HostTracer requires sim.large_eddy_model = "
                         "StrainEddy or SubgridTke on every level" + level_suffix;
                return false;
            }
            if (level_turbulence.planar_smag) {
                reason = "SBM particle mixing HostTracer does not support sim.large_eddy_model = "
                         "PlanarSmagorinsky" + level_suffix + ": its horizontal-only closure "
                         "leaves vertical mixing to a PBL scheme, which SBM does not support";
                return false;
            }
            if (level_turbulence.large_eddy_model != turbulence.front().large_eddy_model) {
                reason = "SBM particle mixing HostTracer requires the same "
                         "sim.large_eddy_model on every level";
                return false;
            }
        } else if (level_turbulence.large_eddy_model != SubgridType::None) {
            reason = "SBM particle mixing " + policy + " does not mix the spectrum with "
                     "ATMSIM's LES closure (sim.large_eddy_model)" + level_suffix +
                     "; set sim.collect_mixing_settings = HostTracer";
            return false;
        }
    }
    if (config.policy == ParticleExchangePolicy::None) { return true; }
    atmsim_ancillary::DiffusionGrid exchange_mesh = atmsim_ancillary::DiffusionGrid::UniformSpacing;
    if (!check_mixing_grid(mesh, exchange_mesh, reason, terrain_check_enabled)) {
        return false;
    }
    if (exchange_mesh == atmsim_ancillary::DiffusionGrid::VaryingSpacing && turbulence.size() != 1) {
        reason = "SBM particle mixing on a terrain-fitted (VaryingSpacing) mesh is qualified on "
                 "one level only";
        return false;
    }
    return true;
}

bool
validate_mixing_face_config (const ParticleExchangeConfig& config,
                                     const SBMDomainFaceConfig& boundaries,
                                     std::string& reason)
{
    reason.clear();
    for (int face = 0; face < domain_face_count; ++face) {
        const auto kind = boundaries.kind[static_cast<std::size_t>(face)];
        const auto diffusion = boundaries.diffusion[static_cast<std::size_t>(face)];
        if (diffusion != atmsim_ancillary::FaceBoundaryType::Closed &&
            kind != AdvectionFaceCondition::ImposedInflow) {
            reason = std::string("SBM particle mixing can exchange only through an inflow "
                                 "face, not the ") + face_class_name(kind) + " face " +
                     face_label(face);
            return false;
        }
    }
    if (config.policy == ParticleExchangePolicy::None) { return true; }
    for (const int face : {2, 2 + AMREX_SPACEDIM}) {
        if (boundaries.diffusion[static_cast<std::size_t>(face)] ==
            atmsim_ancillary::FaceBoundaryType::DirichletIfInflow) {
            reason = std::string("SBM particle mixing ") + particle_exchange_name(config.policy) +
                     " does not support an throughflow " + face_label(face) +
                     " face: ATMSIM's vertical scalar diffusion has no inward-only rule to follow";
            return false;
        }
    }
    return true;
}

std::string
mixing_config_schema (const ParticleExchangeConfig& config)
{
    if (config.policy == ParticleExchangePolicy::None) { return {}; }
    return config.identity() + "\ndiffusion=two-point-low-host-high-group-fct-v1";
}

std::string
mixing_config_schema (const ParticleExchangeConfig& config,
                        const SBMDomainFaceConfig& boundaries)
{
    std::string schema = mixing_config_schema(config);
    if (schema.empty() || !boundaries.has_open_face()) { return schema; }
    schema += "\nboundary-diffusion=open-faces-v1";
    for (const int face : {0, 3, 1, 4, 2, 5}) {
        const auto kind = boundaries.kind[static_cast<std::size_t>(face)];
        if (kind == AdvectionFaceCondition::Periodic || kind == AdvectionFaceCondition::SolidWall) {
            continue;
        }
        schema += std::string(";") + face_label(face) + '=' +
                  diffusion_face_class_name(boundaries.diffusion[static_cast<std::size_t>(face)]);
    }
    return schema;
}

std::string
mixing_config_schema (const ParticleExchangeConfig& config,
                        const SBMDomainFaceConfig& boundaries,
                        const atmsim_ancillary::DiffusionGrid mesh)
{
    std::string schema = mixing_config_schema(config, boundaries);
    if (schema.empty() || mesh != atmsim_ancillary::DiffusionGrid::VaryingSpacing) { return schema; }
    return schema + "\nterrain-diffusion=diagonal-low-matched-native-high-v1;"
                    "walls=complete-mapped-closure,quadratic-height-ghosts;"
                    "sides=face-trace";
}

bool
particle_exchange_coefficients (const ParticleExchangeConfig& config,
                              atmsim_ancillary::DiffusionCoefficientSet& coefficients,
                              std::string& reason)
{
    if (!validate_particle_exchange_config(config, reason)) { return false; }
    coefficients = {};
    switch (config.policy) {
    case ParticleExchangePolicy::None:
        reason = "particle mixing policy None has no diffusion coefficients";
        return false;
    case ParticleExchangePolicy::FixedDiffusivity:
        coefficients.horizontal.base_diffusivity = config.horizontal_diffusivity;
        coefficients.vertical.base_diffusivity = config.vertical_diffusivity;
        coefficients.mode.diffusivity_is_kinematic = true;
        coefficients.mode.include_eddy = false;
        return true;
    case ParticleExchangePolicy::HostTracer:
        for (auto* channel : {&coefficients.horizontal, &coefficients.vertical}) {
            channel->base_diffusivity = amrex::Real(0.0);
            channel->eddy_horiz_index = EddyCoeffIds::Tracer_h;
            channel->eddy_vertical_comp = EddyCoeffIds::Tracer_v;
        }
        coefficients.mode.diffusivity_is_kinematic = false;
        coefficients.mode.include_eddy = true;
        return true;
    }
    reason = "unknown particle mixing policy";
    return false;
}

bool
check_mixing_grid (const MeshType grid_kind,
                      atmsim_ancillary::DiffusionGrid& mesh,
                      std::string& reason,
                      const bool terrain_check_enabled)
{
    reason.clear();
    if (grid_kind == MeshType::VaryingSpacing && terrain_check_enabled) {
        mesh = atmsim_ancillary::DiffusionGrid::VaryingSpacing;
        return true;
    }
    if (grid_kind == MeshType::UniformSpacing) {
        mesh = atmsim_ancillary::DiffusionGrid::UniformSpacing;
        return true;
    }
    if (grid_kind == MeshType::GradedSpacing) {
        mesh = atmsim_ancillary::DiffusionGrid::GradedSpacing;
        return true;
    }
    reason = "SBM particle mixing on a terrain-fitted (VaryingSpacing) mesh has not passed its "
             "release gates; sim.sbm_particle_mix_terrain_check enables it for "
             "sbm_qual_checks only";
    return false;
}

bool
build_particle_exchange_transmissibility (
    const ParticleExchangeConfig& config,
    const amrex::Geometry& geom,
    const atmsim_ancillary::DiffusionMetricFields& metrics,
    const amrex::MultiFab& density,
    const int density_index,
    const amrex::MultiFab* turbulent_diffusivity,
    atmsim_ancillary::FaceConductanceField& face_transfer_coef,
    std::string& diagnostic)
{
    return build_particle_exchange_transmissibility(
        config, geom, metrics, density, density_index, turbulent_diffusivity,
        atmsim_ancillary::DiffusionBoundarySpec{}, face_transfer_coef, diagnostic);
}

bool
build_particle_exchange_transmissibility (
    const ParticleExchangeConfig& config,
    const amrex::Geometry& geom,
    const atmsim_ancillary::DiffusionMetricFields& metrics,
    const amrex::MultiFab& density,
    const int density_index,
    const amrex::MultiFab* turbulent_diffusivity,
    const atmsim_ancillary::DiffusionBoundarySpec& boundary,
    atmsim_ancillary::FaceConductanceField& face_transfer_coef,
    std::string& diagnostic)
{
    if (!validate_particle_exchange_config(config, diagnostic)) { return false; }
    if (config.policy == ParticleExchangePolicy::None) {
        if (!face_transfer_coef.is_defined() || face_transfer_coef.nComp() != 1) {
            diagnostic = "particle mixing face_transfer_coef requires one face component";
            return false;
        }
        face_transfer_coef.setVal(amrex::Real(0.0));
        return true;
    }
    atmsim_ancillary::DiffusionCoefficientSet coefficients;
    if (!particle_exchange_coefficients(config, coefficients, diagnostic)) { return false; }
    if (!atmsim_ancillary::MakeDiffusionConductance(
            face_transfer_coef, geom, metrics, coefficients, density, density_index,
            turbulent_diffusivity, boundary, diagnostic)) {
        diagnostic = std::string("SBM particle mixing ") +
                     particle_exchange_name(config.policy) + ": " + diagnostic;
        return false;
    }
    return true;
}

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
terrain_cell_vertical_span (const amrex::Array4<const amrex::Real>& z,
                   const int i, const int j, const int k) noexcept
{
    const TerrainCellExtents d = ComputeTerrainCellDiffs(i, j, k, z);
    const amrex::Real drop = std::sqrt(d.dx_span * d.dx_span + d.dy_span * d.dy_span) / d.dz;
    return (amrex::Math::isfinite(drop) && d.dz > amrex::Real(0.0))
               ? drop : std::numeric_limits<amrex::Real>::infinity();
}

}

bool
check_grid_mixing_mesh (const amrex::MultiFab& z_node_heights,
                               const amrex::BoxArray& cells,
                               const amrex::Real max_vertical_span,
                               std::string& reason)
{
    reason.clear();
    if (z_node_heights.boxArray() != amrex::convert(cells, amrex::IntVect(1))) {
        reason = "the terrain intake_gate requires nodal heights on the cell layout";
        return false;
    }
    const amrex::Box domain = cells.minimalBox();
    const auto lo = amrex::lbound(domain);
    const auto len = amrex::length(domain);
    amrex::ReduceOps<amrex::ReduceOpMax> max_span_op;
    amrex::ReduceData<amrex::Real> max_span_data(max_span_op);
    for (amrex::MFIter mfi(z_node_heights, false); mfi.isValid(); ++mfi) {
        const auto z = z_node_heights.const_array(mfi);
        max_span_op.eval(amrex::enclosedCells(mfi.validbox()), max_span_data,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real> {
                return {terrain_cell_vertical_span(z, i, j, k)};
            });
    }
    amrex::Real worst = amrex::get<0>(max_span_data.value(max_span_op));
    amrex::ParallelAllReduce::Max(worst, amrex::ParallelContext::CommunicatorSub());
    if (worst <= max_vertical_span) { return true; }

    amrex::ReduceOps<amrex::ReduceOpMin> min_index_op;
    amrex::ReduceData<amrex::Long> min_index_data(min_index_op);
    for (amrex::MFIter mfi(z_node_heights, false); mfi.isValid(); ++mfi) {
        const auto z = z_node_heights.const_array(mfi);
        min_index_op.eval(amrex::enclosedCells(mfi.validbox()), min_index_data,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Long> {
                const amrex::Real drop = terrain_cell_vertical_span(z, i, j, k);
                const amrex::Long index = (i - lo.x) + amrex::Long(len.x) *
                                          ((j - lo.y) + amrex::Long(len.y) * (k - lo.z));
                return {drop >= worst ? index : std::numeric_limits<amrex::Long>::max()};
            });
    }
    amrex::Long first = amrex::get<0>(min_index_data.value(min_index_op));
    amrex::ParallelAllReduce::Min(first, amrex::ParallelContext::CommunicatorSub());
    const amrex::Long i = first % len.x;
    const amrex::Long j = (first / len.x) % len.y;
    const amrex::Long k = first / (amrex::Long(len.x) * len.y);
    std::ostringstream message;
    message.precision(6);
    message << "SBM terrain particle mixing is qualified for terrain dropping at most "
            << max_vertical_span << " cell slab_depth across a cell; cell (" << i + lo.x << ","
            << j + lo.y << "," << k + lo.z << ") drops ";
    if (std::isfinite(worst)) {
        message << worst;
    } else {
        message << "with a nonfinite or nonpositive slab_depth";
    }
    reason = message.str();
    return false;
}

atmsim_ancillary::DiffusionBoundarySpec
particle_exchange_boundary (const SBMDomainFaceConfig& boundaries,
                          const std::array<const amrex::MultiFab*, AMREX_SPACEDIM>& carrier_fields)
{
    atmsim_ancillary::DiffusionBoundarySpec boundary;
    boundary.kind = boundaries.diffusion;
    boundary.carrier_fields = carrier_fields;
    return boundary;
}

}
