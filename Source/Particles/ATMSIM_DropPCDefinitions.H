#ifndef DROP_PC_DEFINITIONS_H_
#define DROP_PC_DEFINITIONS_H_


#include <AMReX_Enum.H>
#include <AMReX_Array.H>
#include <AMReX_REAL.H>
#include <AMReX_Particles.H>
#include "AtmSim_IndexMap.H"
#include <cmath>
#include "AtmSim_NumConst.H"
#include "ATMSIMPC.H"
#include "ATMSIM_DropInitialization.H"

struct DropCellGeometry
{
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dx;
    amrex::Array4<amrex::Real const> z_node_heights;
    bool dz_varies = false;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real operator() (int i, int j, int k) const noexcept
    {
        if (!dz_varies) { return dx[0]*dx[1]*dx[2]; }
        return dx[0]*dx[1]*AtmSimParticleGeometry::cell_z_extent(z_node_heights, i, j, k);
    }
};

namespace CloudDropPCDefn {
    using DropSpeciesMassPtrs = amrex::GpuArray<amrex::ParticleReal*,DropInitLimits::max_species_count>;
    using DropAerosolMassPtrs = amrex::GpuArray<amrex::ParticleReal*,DropInitLimits::max_aerosol_count>;

    using DropRealFields = AtmSimParticlesRealIdx;

    using DropIntFields = AtmSimParticlesIntIdx;

    struct DropIntSoA_RT
    {
        enum {
            active = 0,
            ncomps
        };
    };

    struct DropRealSoA_RT
    {
        enum {
            radius = 0,
            droplet_weight,
            fall_speed_model,
            uid,
            ncomps
        };
    };

    struct DropIceSoA_RT
    {
        enum {
            freeze_temp = 0,
            a,
            c,
            m_accreted_liq,
            monomer_number_field,
            ncomps
        };
    };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int real_aerosol_idx (const int a_i,
                   const int a_aerosol_count,
                   const int a_species_count   )
{
    amrex::ignore_unused(a_aerosol_count);
    amrex::ignore_unused(a_species_count);
    return    CloudDropPCDefn::DropRealSoA_RT::ncomps
            + a_i;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int real_species_idx (const int a_i,
                   const int a_aerosol_count,
                   const int a_species_count   )
{
    amrex::ignore_unused(a_species_count);
    return    CloudDropPCDefn::DropRealSoA_RT::ncomps
            + a_aerosol_count
            + a_i;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int full_aerosol_idx (const int a_i,
                  const int a_aerosol_count,
                  const int a_species_count   )
{
    return CloudDropPCDefn::DropRealFields::ncomps + real_aerosol_idx(a_i,a_aerosol_count,a_species_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int full_species_idx (const int a_i,
                  const int a_aerosol_count,
                  const int a_species_count   )
{
    return CloudDropPCDefn::DropRealFields::ncomps + real_species_idx(a_i,a_aerosol_count,a_species_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int real_ice_freeze_temp_idx (const int a_aerosol_count,
                         const int a_species_count   )
{
    return   CloudDropPCDefn::DropRealSoA_RT::ncomps
           + a_aerosol_count
           + a_species_count
           + CloudDropPCDefn::DropIceSoA_RT::freeze_temp;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int real_ice_a_axis_idx (const int a_aerosol_count,
                       const int a_species_count   )
{
    return   CloudDropPCDefn::DropRealSoA_RT::ncomps
           + a_aerosol_count
           + a_species_count
           + CloudDropPCDefn::DropIceSoA_RT::a;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int real_ice_c_axis_idx (const int a_aerosol_count,
                       const int a_species_count   )
{
    return   CloudDropPCDefn::DropRealSoA_RT::ncomps
           + a_aerosol_count
           + a_species_count
           + CloudDropPCDefn::DropIceSoA_RT::c;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int real_ice_rime_mass_idx (const int a_aerosol_count,
                           const int a_species_count   )
{
    return   CloudDropPCDefn::DropRealSoA_RT::ncomps
           + a_aerosol_count
           + a_species_count
           + CloudDropPCDefn::DropIceSoA_RT::m_accreted_liq;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int real_ice_monomer_count_idx (const int a_aerosol_count,
                           const int a_species_count   )
{
    return   CloudDropPCDefn::DropRealSoA_RT::ncomps
           + a_aerosol_count
           + a_species_count
           + CloudDropPCDefn::DropIceSoA_RT::monomer_number_field;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int full_ice_freeze_temp_idx (const int a_aerosol_count,
                        const int a_species_count   )
{
    return CloudDropPCDefn::DropRealFields::ncomps + real_ice_freeze_temp_idx(a_aerosol_count,a_species_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int full_ice_a_axis_idx (const int a_aerosol_count,
                      const int a_species_count   )
{
    return CloudDropPCDefn::DropRealFields::ncomps + real_ice_a_axis_idx(a_aerosol_count,a_species_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int full_ice_c_axis_idx (const int a_aerosol_count,
                      const int a_species_count   )
{
    return CloudDropPCDefn::DropRealFields::ncomps + real_ice_c_axis_idx(a_aerosol_count,a_species_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int full_ice_rime_mass_idx (const int a_aerosol_count,
                          const int a_species_count   )
{
    return CloudDropPCDefn::DropRealFields::ncomps + real_ice_rime_mass_idx(a_aerosol_count,a_species_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int full_ice_monomer_count_idx (const int a_aerosol_count,
                          const int a_species_count   )
{
    return CloudDropPCDefn::DropRealFields::ncomps + real_ice_monomer_count_idx(a_aerosol_count,a_species_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static auto ice_particle_density (const amrex::ParticleReal a_a,
                     const amrex::ParticleReal a_c,
                     const amrex::ParticleReal a_drop_masses   )
{
    auto vol = static_cast<amrex::ParticleReal>(sphere_volume_factor)*a_a*a_a*a_c;
    if (vol == amrex::ParticleReal(0)) {
        AMREX_ALWAYS_ASSERT(a_drop_masses == amrex::ParticleReal(0));
        return amrex::ParticleReal(0);
    } else {
        return a_drop_masses/vol;
    }
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static amrex::ParticleReal drop_total_mass ( const int a_field_indices,
                           const int a_species_kinds,
                           const int a_aerosol_kinds,
                           const CloudDropPCDefn::DropSpeciesMassPtrs& a_species_masses,
                           const CloudDropPCDefn::DropAerosolMassPtrs& a_aerosol_masses    )
{
    amrex::ParticleReal retval = zero;
    for (int j = 0; j < a_species_kinds; j++) {
        retval += a_species_masses[j][a_field_indices];
    }
    for (int j = 0; j < a_aerosol_kinds; j++) {
        retval += a_aerosol_masses[j][a_field_indices];
    }
    return retval;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static amrex::ParticleReal drop_eff_radius ( const int a_field_indices,
                                 const int a_water_idx,
                                 amrex::ParticleReal a_drop_density,
                                 const int a_species_kinds,
                                 const int a_aerosol_kinds,
                                 const int* const a_species_soluble_arr,
                                 const int* const a_aerosol_soluble_arr,
                                 const CloudDropPCDefn::DropSpeciesMassPtrs& a_species_masses,
                                 const CloudDropPCDefn::DropAerosolMassPtrs& a_aerosol_masses,
                                 const amrex::ParticleReal* const a_species_density,
                                 const amrex::ParticleReal* const a_aerosol_density    )
{
    amrex::ParticleReal m_w = a_species_masses[a_water_idx][a_field_indices];
    amrex::ParticleReal m_s = zero;
    amrex::ParticleReal m_p = zero;
    amrex::ParticleReal particle_density = zero;
    for (int j = 0; j < a_species_kinds; j++) {
        if (j == a_water_idx) { continue; }
        if (a_species_soluble_arr[j]) {
            m_s += a_species_masses[j][a_field_indices];
        } else {
            m_p += a_species_masses[j][a_field_indices];
            particle_density += a_species_density[j]*a_species_masses[j][a_field_indices];
        }
    }
    for (int j = 0; j < a_aerosol_kinds; j++) {
        if (a_aerosol_soluble_arr[j]) {
            m_s += a_aerosol_masses[j][a_field_indices];
        } else {
            m_p += a_aerosol_masses[j][a_field_indices];
            particle_density += a_aerosol_density[j]*a_aerosol_masses[j][a_field_indices];
        }
    }
    const auto particle_density_mean = particle_density / amrex::max(m_p, std::numeric_limits<amrex::ParticleReal>::min());
    particle_density = (m_p > zero) ? particle_density_mean : one;
    auto m_t = m_w + m_s + (a_drop_density/particle_density)*m_p;
    auto effective_radius = std::cbrt(m_t / (sphere_volume_factor*a_drop_density));
    return effective_radius;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static amrex::ParticleReal drop_ice_nuc_surface_area (
    const int a_field_indices,
    const int a_species_kinds,
    const int a_aerosol_kinds,
    const int* const a_species_ice_nuc_flag,
    const int* const a_aerosol_ice_nuc_flag,
    const CloudDropPCDefn::DropSpeciesMassPtrs& a_species_masses,
    const CloudDropPCDefn::DropAerosolMassPtrs& a_aerosol_masses,
    const amrex::ParticleReal* const a_species_density,
    const amrex::ParticleReal* const a_aerosol_density       )
{
    amrex::ParticleReal summed_area = 0.0;

    for (int j = 0; j < a_species_kinds; j++) {
        if (a_species_ice_nuc_flag[j] && a_species_masses[j][a_field_indices] > 0.0) {
            auto vol = a_species_masses[j][a_field_indices] / a_species_density[j];
            auto r = std::cbrt(vol * 3.0 / (4.0 * PI));
            summed_area += 4.0 * PI * r * r;
        }
    }

    for (int j = 0; j < a_aerosol_kinds; j++) {
        if (a_aerosol_ice_nuc_flag[j] && a_aerosol_masses[j][a_field_indices] > 0.0) {
            auto vol = a_aerosol_masses[j][a_field_indices] / a_aerosol_density[j];
            auto r = std::cbrt(vol * 3.0 / (4.0 * PI));
            summed_area += 4.0 * PI * r * r;
        }
    }

    return summed_area;
}

struct IceNucSiteParams {

    IceNucSiteParams () = default;

    amrex::Real a0 = 1.0;
    amrex::Real a1 = 0.517;
    amrex::Real a2 = 8.934;

    amrex::Real freeze_temp_lo = -36.0;
    amrex::Real freeze_temp_hi = -12.0;
    amrex::Real homog_freeze_temp = -38.0;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real n_s (amrex::Real Temp_Celsius) const {
        return a0 * std::exp(-a1 * Temp_Celsius + a2);
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real freeze_probability (amrex::Real Temp_Celsius, amrex::Real A) const {
        return 1.0 - std::exp(-A * n_s(Temp_Celsius));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real sample_freeze_temp (amrex::Real u, amrex::Real A) const {
        if (A <= 0.0) {
            return homog_freeze_temp + 273.15;
        }

        auto prob_upper = freeze_probability(freeze_temp_lo, A);
        if (u > prob_upper) {
            return homog_freeze_temp + amrex::Real(273.15);
        }

        auto y = -std::log(amrex::Real(1) - u);
        auto Temp_Celsius = (a2 - std::log(y / (A * a0))) / a1;

        Temp_Celsius = std::max(Temp_Celsius, freeze_temp_lo);
        Temp_Celsius = std::min(Temp_Celsius, freeze_temp_hi);

        return Temp_Celsius + amrex::Real(273.15);
    }
};

AMREX_ENUM (DropletPhase,
    ice,
    water,
    mixed
);

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static auto drop_liquid_fraction ( const int a_p,
                                const int a_water_species,
                                const int a_ice_species,
                                const CloudDropPCDefn::DropSpeciesMassPtrs& a_species_masses   )
{
    if (a_ice_species < 0) { return amrex::ParticleReal(1); }
    auto m_liquid_mass = a_species_masses[a_water_species][a_p];
    auto m_layer_ice   = a_species_masses[a_ice_species][a_p];
    auto condensate_mass  = m_liquid_mass + m_layer_ice;
    return (condensate_mass > amrex::ParticleReal(0)) ? (m_liquid_mass/condensate_mass) : amrex::ParticleReal(1);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static auto drop_phase ( const int a_p,
                      const int a_water_species,
                      const int a_ice_species,
                      const CloudDropPCDefn::DropSpeciesMassPtrs& a_species_masses   )
{
    if (a_ice_species < 0) {
        return DropletPhase::water;
    } else {
        auto m_liquid_mass = a_species_masses[a_water_species][a_p];
        auto m_layer_ice   = a_species_masses[a_ice_species][a_p];
        if (m_layer_ice > 0.0) {
            return (m_liquid_mass > 0.0) ? DropletPhase::mixed : DropletPhase::ice;
        } else {
            return DropletPhase::water;
        }
    }
}

AMREX_ENUM(CloudDropTerminalVelocityType,
    SquareRadiusLaw,
    PowerLawRain,
    DragRegimeRain,
    IceCrystalFall
);

enum struct DropMergeKernelKind {
    additive_sum_kernel,
    gravity_collision_kernel,
    efficiency_collision_kernel,
    table_collision_kernel,
    geometric
};

AMREX_ENUM(CloudDropRelativeVelocityType,
    term_fall_vel,
    lab_frame_velocity,
    radial_speed
);

enum struct DropMassStepScheme {
    EMBEDDED3, RK4, BE, CN, IMPLICIT2
};

#endif

