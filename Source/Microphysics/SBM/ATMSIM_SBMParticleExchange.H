#ifndef ATMSIM_SBM_PARTICLE_EXCHANGE_H_
#define ATMSIM_SBM_PARTICLE_EXCHANGE_H_

#include "ATMSIM_AncillaryDiffusion.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_SBMDomainFaces.H"

#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <array>
#include <limits>
#include <string>
#include <vector>

namespace atmsim_sbm {

enum class ParticleExchangePolicy { None, FixedDiffusivity, HostTracer };

struct ParticleExchangeConfig
{
    ParticleExchangePolicy policy{ParticleExchangePolicy::None};
    amrex::Real horizontal_diffusivity{0};
    amrex::Real vertical_diffusivity{0};

    [[nodiscard]] std::string identity () const;
};

[[nodiscard]] const char* particle_exchange_name (ParticleExchangePolicy policy) noexcept;

[[nodiscard]] bool parse_particle_exchange_policy (const std::string& name,
                                                 ParticleExchangePolicy& policy);

[[nodiscard]] bool validate_particle_exchange_config (const ParticleExchangeConfig& config,
                                                    std::string& reason);

[[nodiscard]] bool parse_mixing_settings (const std::string& name,
                                                amrex::Real horizontal_diffusivity,
                                                amrex::Real vertical_diffusivity,
                                                ParticleExchangeConfig& config,
                                                std::string& reason);

[[nodiscard]] bool check_mixing_on_host (const ParticleExchangeConfig& config,
                                                  const std::vector<TurbulenceConfig>& turbulence,
                                                  TransportCoeffMode molecular,
                                                  MeshType mesh,
                                                  std::string& reason);

[[nodiscard]] bool check_mixing_on_host (const ParticleExchangeConfig& config,
                                                  const std::vector<TurbulenceConfig>& turbulence,
                                                  TransportCoeffMode molecular,
                                                  MeshType mesh,
                                                  bool terrain_check_enabled,
                                                  std::string& reason);

[[nodiscard]] bool validate_mixing_face_config (
    const ParticleExchangeConfig& config,
    const SBMDomainFaceConfig& boundaries,
    std::string& reason);

[[nodiscard]] std::string mixing_config_schema (const ParticleExchangeConfig& config);

[[nodiscard]] std::string mixing_config_schema (const ParticleExchangeConfig& config,
                                                  const SBMDomainFaceConfig& boundaries);

[[nodiscard]] bool particle_exchange_coefficients (
    const ParticleExchangeConfig& config,
    atmsim_ancillary::DiffusionCoefficientSet& coefficients,
    std::string& reason);

[[nodiscard]] bool check_mixing_grid (MeshType grid_kind,
                                         atmsim_ancillary::DiffusionGrid& mesh,
                                         std::string& reason,
                                         bool terrain_check_enabled = false);

[[nodiscard]] bool check_grid_mixing_mesh (const amrex::MultiFab& z_node_heights,
                                                  const amrex::BoxArray& cells,
                                                  amrex::Real max_vertical_span,
                                                  std::string& reason);

[[nodiscard]] bool build_particle_exchange_transmissibility (
    const ParticleExchangeConfig& config,
    const amrex::Geometry& geom,
    const atmsim_ancillary::DiffusionMetricFields& metrics,
    const amrex::MultiFab& density,
    int density_index,
    const amrex::MultiFab* turbulent_diffusivity,
    atmsim_ancillary::FaceConductanceField& face_transfer_coef,
    std::string& diagnostic);

[[nodiscard]] bool build_particle_exchange_transmissibility (
    const ParticleExchangeConfig& config,
    const amrex::Geometry& geom,
    const atmsim_ancillary::DiffusionMetricFields& metrics,
    const amrex::MultiFab& density,
    int density_index,
    const amrex::MultiFab* turbulent_diffusivity,
    const atmsim_ancillary::DiffusionBoundarySpec& boundary,
    atmsim_ancillary::FaceConductanceField& face_transfer_coef,
    std::string& diagnostic);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
diffusion_rate_ratio (const amrex::Real high, const amrex::Real low) noexcept
{
    if (!amrex::Math::isfinite(high) || !amrex::Math::isfinite(low)) {
        return std::numeric_limits<amrex::Real>::quiet_NaN();
    }
    if (low == amrex::Real(0.0)) { return amrex::Real(1.0); }
    if (high == amrex::Real(0.0) || (high > amrex::Real(0.0)) != (low > amrex::Real(0.0))) {
        return amrex::Real(0.0);
    }
    const amrex::Real h = amrex::Math::abs(high);
    const amrex::Real l = amrex::Math::abs(low);
    return h < l ? h / l : amrex::Real(1.0);
}

[[nodiscard]] std::string mixing_config_schema (const ParticleExchangeConfig& config,
                                                  const SBMDomainFaceConfig& boundaries,
                                                  atmsim_ancillary::DiffusionGrid mesh);

[[nodiscard]] atmsim_ancillary::DiffusionBoundarySpec particle_exchange_boundary (
    const SBMDomainFaceConfig& boundaries,
    const std::array<const amrex::MultiFab*, AMREX_SPACEDIM>& carrier_fields);

}

#endif
