#include "AtmSim_Constants.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_CloudDropPC.H"
#include "ATMSIM_DropCoalescenceKernels.H"
#include "ATMSIM_SuperDropletPhaseExchange.H"
#include "AtmSim_SuperDropletPCRiming.H"
#include <AMReX_TracerParticle_mod_K.H>
#include "ATMSIM_InterpolationUtils.H"


using namespace amrex;
using namespace DropMassExchange_SV;
using namespace CloudDropPCDefn;
using namespace DropRiming;

namespace {
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void merge_positive_remainder_pair (
        const int a_i, const int a_j,
        const ParticleReal a_merge_ratio,
        ParticleReal* const a_freeze_temp,
        const int a_n_species, const DropSpeciesMassPtrs& a_species_mass_arr,
        const int a_n_aerosol, const DropAerosolMassPtrs& a_aerosol_mass_arr)
    {
        a_freeze_temp[a_i] = std::max(a_freeze_temp[a_j], a_freeze_temp[a_i]);
        for (int n = 0; n < a_n_species; n++) { a_species_mass_arr[n][a_i] += a_merge_ratio * a_species_mass_arr[n][a_j]; }
        for (int n = 0; n < a_n_aerosol; n++) { a_aerosol_mass_arr[n][a_i] += a_merge_ratio * a_aerosol_mass_arr[n][a_j]; }
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE
    void merge_zero_remainder_pair (
        const int a_i, const int a_j,
        const ParticleReal a_merge_ratio,
        ParticleReal* const a_multiplicity,
        ParticleReal* const a_freeze_temp,
        const int a_n_species, const DropSpeciesMassPtrs& a_species_mass_arr,
        const int a_n_aerosol, const DropAerosolMassPtrs& a_aerosol_mass_arr)
    {
        ParticleReal dm = std::floor(a_multiplicity[a_j]/2);
        a_multiplicity[a_i] = dm;
        a_multiplicity[a_j] -= dm;
        a_freeze_temp[a_i] = a_freeze_temp[a_j] = std::max(a_freeze_temp[a_j], a_freeze_temp[a_i]);
        for (int n = 0; n < a_n_species; n++) {
            a_species_mass_arr[n][a_j] += a_merge_ratio * a_species_mass_arr[n][a_i];
            a_species_mass_arr[n][a_i] = a_species_mass_arr[n][a_j];
        }
        for (int n = 0; n < a_n_aerosol; n++) {
            a_aerosol_mass_arr[n][a_j] += a_merge_ratio * a_aerosol_mass_arr[n][a_i];
            a_aerosol_mass_arr[n][a_i] = a_aerosol_mass_arr[n][a_j];
        }
    }
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static ParticleReal sample_merge_count ( const RandomEngine& a_rand_generator,
                                       const Real a_p   )
{
    ParticleReal p_int = std::floor(a_p);
    ParticleReal gamma = p_int;
    if (Random(a_rand_generator) < (a_p-p_int)) { gamma += 1; }
    return gamma;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static void merge_drop_pair_attribs (const int a_i,
                                 const int a_j,
                                 const int* const a_collected_flag,
                                 const ParticleReal* const a_merge_ratio,
                                 const ParticleReal* const a_remainder,
                                 ParticleReal* const a_drop_masses,
                                 ParticleReal* const a_radius,
                                 ParticleReal* const a_freeze_temp,
                                 ParticleReal* const a_multiplicity,
                                 const int a_n_species,
                                 const DropSpeciesMassPtrs& a_species_mass_arr,
                                 const int a_n_aerosol,
                                 const DropAerosolMassPtrs& a_aerosol_mass_arr  )
{
    int i = a_i;
    int j = a_j;
    auto gamma = a_merge_ratio[i];
    AMREX_ALWAYS_ASSERT(gamma == a_merge_ratio[j]);
    AMREX_ALWAYS_ASSERT(a_remainder[a_i] >= ParticleReal(zero));

    if ( a_remainder[a_i] > 0 ) {

        if (a_collected_flag[i]) {
            a_multiplicity[i] -= gamma * a_multiplicity[j];
        } else {
            auto r3 = gamma*a_radius[j]*a_radius[j]*a_radius[j]
                          + a_radius[i]*a_radius[i]*a_radius[i];
            a_radius[i] = std::cbrt(r3);
            a_drop_masses[i] += gamma * a_drop_masses[j];
            merge_positive_remainder_pair(i, j, gamma, a_freeze_temp, a_n_species, a_species_mass_arr, a_n_aerosol, a_aerosol_mass_arr);
        }

    } else if ( a_remainder[a_i] == 0 ) {

        if (a_collected_flag[i]) {
            auto r3 = gamma*a_radius[i]*a_radius[i]*a_radius[i]
                          + a_radius[j]*a_radius[j]*a_radius[j];
            a_radius[i] = a_radius[j] = std::cbrt(r3);
            a_drop_masses[j] += gamma * a_drop_masses[i];
            a_drop_masses[i] = a_drop_masses[j];
            merge_zero_remainder_pair(i, j, gamma, a_multiplicity, a_freeze_temp, a_n_species, a_species_mass_arr, a_n_aerosol, a_aerosol_mass_arr);
        }

    }

}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static void merge_ice_pair_attribs (const int a_i,
                                 const int a_j,
                                 const int a_ice_species_idx,
                                 const Real a_frozen_density,
                                 const Real a_min_density,
                                 const int* const a_collected_flag,
                                 const ParticleReal* const a_merge_ratio,
                                 const ParticleReal* const a_remainder,
                                 ParticleReal* const a_freeze_temp,
                                 ParticleReal* const a_a,
                                 ParticleReal* const a_c,
                                 ParticleReal* const a_rime_mass,
                                 ParticleReal* const a_monomer_count,
                                 ParticleReal* const a_multiplicity,
                                 const int a_n_species,
                                 const DropSpeciesMassPtrs& a_species_mass_arr,
                                 const int a_n_aerosol,
                                 const DropAerosolMassPtrs& a_aerosol_mass_arr  )
{
    AMREX_ALWAYS_ASSERT(a_merge_ratio[a_i] == a_merge_ratio[a_j]);
    AMREX_ALWAYS_ASSERT(a_remainder[a_i] >= ParticleReal(zero));

    auto gamma = a_merge_ratio[a_i];
    ParticleReal radial_new = ParticleReal(zero);
    ParticleReal axial_new = ParticleReal(zero);
    ParticleReal merged_mass = ParticleReal(zero);

    {
        int i = -1, j = -1;
        if (a_collected_flag[a_i]) {
            AMREX_ALWAYS_ASSERT(!a_collected_flag[a_j]);
            i = a_i;
            j = a_j;
        } else {
            AMREX_ALWAYS_ASSERT(a_collected_flag[a_j]);
            i = a_j;
            j = a_i;
        }

        merged_mass = gamma * a_species_mass_arr[a_ice_species_idx][i] + a_species_mass_arr[a_ice_species_idx][j];
        auto min_merged_volume = ParticleReal(sphere_volume_factor) * (gamma*a_a[i]*a_a[i]*a_c[i] + a_a[j]*a_a[j]*a_c[j]);
        auto mean_ice_density = merged_mass / min_merged_volume;

        auto max_radius_i = std::max(a_a[i], a_c[i]);
        auto max_radius_j = std::max(a_a[j], a_c[j]);

        if (max_radius_i > max_radius_j) {
            if (a_a[i] > a_c[i]) {
                radial_new = a_a[i];
                auto axial_new_min = min_merged_volume / (ParticleReal(sphere_volume_factor)*radial_new*radial_new);
                auto axial_new_max = a_c[i]*gamma + std::min(a_a[j],a_c[j]);
                axial_new = (a_frozen_density-a_min_density) / ((a_frozen_density-mean_ice_density)/axial_new_min + (mean_ice_density-a_min_density)/axial_new_max);
            } else {
                axial_new = a_c[i];
                auto radial_new_min = std::sqrt(min_merged_volume / (ParticleReal(sphere_volume_factor)*axial_new));
                auto radial_new_max = std::sqrt( std::max(std::max(a_a[i],a_a[j]),a_c[j])
                                            * (a_a[i]*gamma + std::min(a_a[j],a_c[j])) );
                radial_new = std::sqrt( (a_frozen_density - a_min_density)
                                    / (   (a_frozen_density-mean_ice_density)/(radial_new_min*radial_new_min)
                                        + (mean_ice_density-a_min_density)/(radial_new_max*radial_new_max)) );
            }
        } else {
            if (a_a[j] > a_c[j]) {
                radial_new = a_a[j];
                auto axial_new_min = min_merged_volume / (ParticleReal(sphere_volume_factor)*radial_new*radial_new);
                auto axial_new_max = a_c[j] + std::min(a_a[i],a_c[i])*gamma;
                axial_new = (a_frozen_density-a_min_density) / ((a_frozen_density-mean_ice_density)/axial_new_min + (mean_ice_density-a_min_density)/axial_new_max);
            } else {
                axial_new = a_c[j];
                auto radial_new_min = std::sqrt(min_merged_volume / (ParticleReal(sphere_volume_factor)*axial_new));
                auto radial_new_max = std::sqrt( std::max(std::max(a_a[j],a_a[i]),a_c[i])
                                            * (a_a[j] + gamma*std::min(a_a[i],a_c[i])) );
                radial_new = std::sqrt( (a_frozen_density - a_min_density)
                                    / (   (a_frozen_density-mean_ice_density)/(radial_new_min*radial_new_min)
                                        + (mean_ice_density-a_min_density)/(radial_new_max*radial_new_max)) );
            }
        }
    }

    if ( a_remainder[a_i] > 0 ) {
        if (a_collected_flag[a_i]) {
            a_multiplicity[a_i] -= gamma * a_multiplicity[a_j];
        } else {
            a_a[a_i] = radial_new;
            a_c[a_i] = axial_new;
            a_rime_mass[a_i] += gamma * a_rime_mass[a_j];
            a_monomer_count[a_i] += gamma * a_monomer_count[a_j];
            merge_positive_remainder_pair(a_i, a_j, gamma, a_freeze_temp, a_n_species, a_species_mass_arr, a_n_aerosol, a_aerosol_mass_arr);
            AMREX_ASSERT(merged_mass == a_species_mass_arr[a_ice_species_idx][a_i]);
        }
    } else {
        if (a_collected_flag[a_i]) {
            a_a[a_i] = a_a[a_j] = radial_new;
            a_c[a_i] = a_c[a_j] = axial_new;
            a_rime_mass[a_j] += gamma * a_rime_mass[a_i]; a_rime_mass[a_i] = a_rime_mass[a_j];
            a_monomer_count[a_j] += gamma * a_monomer_count[a_i]; a_monomer_count[a_i] = a_monomer_count[a_j];
            merge_zero_remainder_pair(a_i, a_j, gamma, a_multiplicity, a_freeze_temp, a_n_species, a_species_mass_arr, a_n_aerosol, a_aerosol_mass_arr);
            AMREX_ASSERT(merged_mass == a_species_mass_arr[a_ice_species_idx][a_i]);
        }
    }
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
static void merge_rime_pair_attribs (const int a_i,
                                 const int a_j,
                                 const int a_water_species_idx,
                                 const int a_ice_species_idx,
                                 const Real a_liquid_density,
                                 const Real a_frozen_density,
                                 const int* const a_collected_flag,
                                 const ParticleReal* const a_merge_ratio,
                                 const ParticleReal* const a_remainder,
                                 const DropletPhase a_phase_first,
                                 const DropletPhase a_phase_second,
                                 const GpuArray<ParticleReal*,AMREX_SPACEDIM>&  ,
                                 ParticleReal* const a_fall_speed,
                                 ParticleReal* const a_radius,
                                 ParticleReal* const a_freeze_temp,
                                 ParticleReal* const a_a,
                                 ParticleReal* const a_c,
                                 ParticleReal* const a_rime_mass,
                                 ParticleReal* const a_monomer_count,
                                 ParticleReal* const a_multiplicity,
                                 const ParticleReal a_T,
                                 const ParticleReal a_medium_density,
                                 const ParticleReal a_P,
                                 const ParticleReal a_vapor_mix,
                                 const ParticleReal a_D,
                                 const massRate<ParticleReal>& a_mass_rate,
                                 const int a_n_species,
                                 const DropSpeciesMassPtrs& a_species_mass_arr,
                                 const int a_n_aerosol,
                                 const DropAerosolMassPtrs& a_aerosol_mass_arr,
                                 const SaturationFormula a_saturation_method  )
{
    AMREX_ALWAYS_ASSERT(a_merge_ratio[a_i] == a_merge_ratio[a_j]);
    AMREX_ALWAYS_ASSERT(a_remainder[a_i] >= ParticleReal(0.0));
    auto gamma = a_merge_ratio[a_i];

    int ice_pair_idx, water_pair_idx;
    if (a_phase_first == DropletPhase::ice) {
        AMREX_ALWAYS_ASSERT(a_phase_second == DropletPhase::water);
        ice_pair_idx = a_i;
        water_pair_idx = a_j;
    } else {
        AMREX_ALWAYS_ASSERT(a_phase_second == DropletPhase::ice);
        ice_pair_idx = a_j;
        water_pair_idx = a_i;
    }

    ParticleReal ice_merge_ratio, water_merge_ratio;
    if (a_collected_flag[ice_pair_idx]) {
        ice_merge_ratio = gamma;
        water_merge_ratio = ParticleReal(one);
    } else {
        ice_merge_ratio = ParticleReal(one);
        water_merge_ratio = gamma;
    }

    const bool is_melting = (a_T >= ParticleReal(melt_temp));
    const ParticleReal drop_water_mass = a_species_mass_arr[a_water_species_idx][water_pair_idx];
    const ParticleReal ice_water_mass  = a_species_mass_arr[a_water_species_idx][ice_pair_idx];

    ParticleReal ice_mass_new, water_mass_new, rime_mass_next;
    if (is_melting) {
        ice_mass_new     = ice_merge_ratio * a_species_mass_arr[a_ice_species_idx][ice_pair_idx];
        water_mass_new = ice_merge_ratio * ice_water_mass + water_merge_ratio * drop_water_mass;
        rime_mass_next  = ice_merge_ratio * a_rime_mass[ice_pair_idx];
    } else {
        ice_mass_new     = ice_merge_ratio * a_species_mass_arr[a_ice_species_idx][ice_pair_idx] + water_merge_ratio * drop_water_mass;
        water_mass_new = ice_merge_ratio * ice_water_mass;
        rime_mass_next  = ice_merge_ratio * a_rime_mass[ice_pair_idx] + water_merge_ratio * drop_water_mass;
    }

    ParticleReal monomer_count_new = ice_merge_ratio * a_monomer_count[ice_pair_idx];

    ParticleReal radial_new = ParticleReal(zero);
    ParticleReal axial_new = ParticleReal(zero);

    if (is_melting) {
        const auto s = ParticleReal(std::cbrt(ice_merge_ratio));
        radial_new = a_a[ice_pair_idx] * s;
        axial_new = a_c[ice_pair_idx] * s;
    } else if (a_radius[water_pair_idx] > std::max(a_a[ice_pair_idx], a_c[ice_pair_idx])) {
        radial_new = axial_new = std::cbrt(ice_mass_new / (ParticleReal(sphere_volume_factor)*a_frozen_density));
    } else {
        auto rime_density = rimeDensityFit( a_radius[water_pair_idx],
                                                          a_a[ice_pair_idx], a_c[ice_pair_idx],
                                                          a_fall_speed[water_pair_idx], a_fall_speed[ice_pair_idx],
                                                          a_liquid_density,
                                                          a_D, a_mass_rate,
                                                          a_T, a_medium_density, a_P, a_vapor_mix, a_saturation_method );
        auto Y_vel_new = ParticleReal(sphere_volume_factor) * ( ice_merge_ratio * a_a[ice_pair_idx]*a_a[ice_pair_idx]*a_c[ice_pair_idx]
                                    + water_merge_ratio * a_radius[water_pair_idx]*a_radius[water_pair_idx]*a_radius[water_pair_idx]
                                                  * (a_liquid_density/rime_density) );
        auto phi = a_c[ice_pair_idx] / a_a[ice_pair_idx];
        if ((phi < ParticleReal(0.8)) || ((phi < ParticleReal(1.25)) && (phi >= ParticleReal(one)))) {
            if (a_collected_flag[ice_pair_idx]) {
                radial_new = std::max(a_a[ice_pair_idx], a_radius[water_pair_idx]*ParticleReal(std::cbrt(a_liquid_density/rime_density)));
            } else {
                radial_new = std::max(a_a[ice_pair_idx], a_radius[water_pair_idx]*ParticleReal(std::cbrt((a_liquid_density/rime_density)*gamma)));
            }
            axial_new = Y_vel_new / (ParticleReal(sphere_volume_factor)*radial_new*radial_new);
        } else {
            if (a_collected_flag[ice_pair_idx]) {
                axial_new = std::max(a_c[ice_pair_idx], a_radius[water_pair_idx]*ParticleReal(std::cbrt(a_liquid_density/rime_density)));
            } else {
                axial_new = std::max(a_c[ice_pair_idx], a_radius[water_pair_idx]*ParticleReal(std::cbrt((a_liquid_density/rime_density)*gamma)));
            }
            radial_new = std::sqrt(Y_vel_new / (ParticleReal(sphere_volume_factor)*axial_new));
        }
    }

    if ( a_remainder[a_i] > 0 ) {
        if (a_collected_flag[a_i]) {
            a_multiplicity[a_i] -= gamma * a_multiplicity[a_j];
        } else {
            a_a[a_i] = radial_new;
            a_c[a_i] = axial_new;
            a_rime_mass[a_i] = rime_mass_next;
            a_monomer_count[a_i] = monomer_count_new;
            a_freeze_temp[a_i] = std::max(a_freeze_temp[a_j], a_freeze_temp[a_i]);
            for (int n = 0; n < a_n_species; n++) {
                if (n == a_water_species_idx) { a_species_mass_arr[n][a_i] = water_mass_new; }
                else if (n == a_ice_species_idx) { a_species_mass_arr[n][a_i] = ice_mass_new; }
                else { a_species_mass_arr[n][a_i] += gamma*a_species_mass_arr[n][a_j]; }
            }
            for (int n = 0; n < a_n_aerosol; n++) { a_aerosol_mass_arr[n][a_i] += gamma * a_aerosol_mass_arr[n][a_j]; }
            AMREX_ASSERT(ice_mass_new == a_species_mass_arr[a_ice_species_idx][a_i]);
        }
    } else {
        if (a_collected_flag[a_i]) {
            ParticleReal dm = std::floor(a_multiplicity[a_j]/2);
            a_multiplicity[a_i] = dm;
            a_multiplicity[a_j] -= dm;
            a_a[a_i] = a_a[a_j] = radial_new;
            a_c[a_i] = a_c[a_j] = axial_new;
            a_rime_mass[a_j] = a_rime_mass[a_i] = rime_mass_next;
            a_monomer_count[a_j] = a_monomer_count[a_i] = monomer_count_new;
            a_freeze_temp[a_i] = a_freeze_temp[a_j] = std::max(a_freeze_temp[a_j], a_freeze_temp[a_i]);
            for (int n = 0; n < a_n_species; n++) {
                if (n == a_water_species_idx) {
                    a_species_mass_arr[n][a_i] = a_species_mass_arr[n][a_j] = water_mass_new;
                } else if (n == a_ice_species_idx) {
                    a_species_mass_arr[n][a_i] = a_species_mass_arr[n][a_j] = ice_mass_new;
                } else {
                    a_species_mass_arr[n][a_j] += gamma*a_species_mass_arr[n][a_i];
                    a_species_mass_arr[n][a_i] = a_species_mass_arr[n][a_j];
                }
            }
            for (int n = 0; n < a_n_aerosol; n++) {
                a_aerosol_mass_arr[n][a_j] += gamma * a_aerosol_mass_arr[n][a_i];
                a_aerosol_mass_arr[n][a_i] = a_aerosol_mass_arr[n][a_j];
            }
            AMREX_ASSERT(ice_mass_new == a_species_mass_arr[a_ice_species_idx][a_i]);
        }
    }
}

void CloudDropPC::ApplyCollisions ( int   a_lev,
                                  double                               a_step_size,
                                  const MultiFab& a_press_mf,
                                  const MultiFab& a_air_density_mf,
                                  const MultiFab& a_temp_mf,
                                  const MultiFab& a_vapor_mix,
                                  const Vector<std::unique_ptr<MultiFab>>& a_nodal_z_coords )
{
    BL_PROFILE("CloudDropPC::ApplyCollisions()");

    const Geometry& geom = m_gdb->Geom(a_lev);
    const auto plo = geom.ProbLoArray();
    const auto dxi = geom.InvCellSizeArray();
    const auto domain = geom.Domain();

    const std::unique_ptr<MultiFab>& phys_z_nodes = a_nodal_z_coords[a_lev];

    const auto liquid_rho_val = m_species_material[m_water_slot]->m_mass_density;
    const auto ice_sp_density = (m_ice_slot >= 0 ? m_species_material[m_ice_slot]->m_mass_density : Real(0));
    const auto water_species_idx = m_water_slot;
    const auto ice_species_idx = m_ice_slot;
    const auto material_props(*(m_species_material[(ice_species_idx>=0?ice_species_idx:water_species_idx)]));
    const SubstanceMaterialCore& material_props_core = material_props;

    const int aerosol_total = m_num_aerosol_kinds;
    const int species_total  = m_num_kinds;

    IntVect bin_size = m_coalescence_block_extent;
    if (!m_split_merge_on_regrid) {
        for (int k = 0; k < a_lev; k++) {
            bin_size *= m_gdb->refRatio(k);
        }
    }

    const ParticleReal cell_volume_recip = dxi[0]*dxi[1]*dxi[2];
    const ParticleReal bin_size_recip
        = ParticleReal(one) / (  static_cast<ParticleReal>(bin_size[0])
                 * static_cast<ParticleReal>(bin_size[1])
                 * static_cast<ParticleReal>(bin_size[2]) );
    const ParticleReal bin_volume_recip = cell_volume_recip*bin_size_recip;
    const bool dz_varies = m_nonuniform_dz;
    const auto dx = geom.CellSizeArray();

    Real total_collision_count = 0;
    const auto& ghost_vec = a_temp_mf.nGrowVect();

    auto kernel_model = m_collision_kernel;
    auto ice_collect_efficiency = ParticleReal(m_ice_aggregation_efficiency);
    auto use_brownian_kernel = m_brownian_collision_enabled;
    auto kernel_velocity_type = m_relative_velocity_mode;

    const auto ctx = assembleProcessContext(a_lev);

    visitParticleTilesSerial(a_lev, ctx,
        [&](ParIterType&  , int grid, ParticleType* pstruct_ptr,
            const DropletProcess::ParticleFieldPtrs& ptrs,
            const DropletProcess::ProcessSetup&  )
    {
        const size_t np = static_cast<size_t>(ptrs.num_particles);
        Box box = a_temp_mf[grid].box(); box.grow(-ghost_vec);
        int ntiles = numTilesInBox(box, true, bin_size);
        auto bin_assigner = GetParticleBin{plo, dxi, domain, bin_size, box};
        DenseBins<ParticleType> bins;
        bins.build( np, pstruct_ptr, ntiles, bin_assigner);
        AMREX_ALWAYS_ASSERT(np == static_cast<size_t>(bins.numItems()));
        AMREX_ALWAYS_ASSERT(bins.numBins() >= 0);
        auto inds = bins.permutationPtr();
        auto offsets = bins.offsetsPtr();

        BL_PROFILE_VAR("CloudDropPC::ApplyCollisions::MCShuffle", shuffle_timer);

#ifdef AMREX_USE_GPU
        {
            Gpu::Buffer<unsigned int> max_bin_particles_buf({0});
            auto max_bin_particles_ptr = max_bin_particles_buf.data();
            ParallelFor( bins.numBins(), [=] AMREX_GPU_DEVICE (int bin_index) noexcept
            {
                auto bin_begin = offsets[bin_index];
                auto bin_offset_hi = offsets[bin_index+1];
                auto bin_particle_count = bin_offset_hi - bin_begin;
                Gpu::Atomic::Max(max_bin_particles_ptr, static_cast<unsigned int>(bin_particle_count));
            });
            Gpu::synchronize();
            auto max_bin_particles = *(max_bin_particles_buf.copyToHost());
            Vector<unsigned int> shuffle_perm(max_bin_particles);
            for (unsigned int i = 0; i < max_bin_particles; i++) { shuffle_perm[i] = i; }
            std::shuffle ( shuffle_perm.begin(),shuffle_perm.end(), m_random_engine );
            Gpu::DeviceVector<unsigned int> shuffle_perm_dev;
            shuffle_perm_dev.resize(max_bin_particles);
            Gpu::copy(  Gpu::hostToDevice,
                        shuffle_perm.begin(),
                        shuffle_perm.end(),
                        shuffle_perm_dev.begin() );
            Gpu::synchronize();
            Gpu::DeviceVector<unsigned int> inds_scratch;
            inds_scratch.resize(np);
            auto shuffle_perm_ptr = shuffle_perm_dev.data();
            auto inds_scratch_ptr = inds_scratch.data();
            ParallelFor( bins.numBins(), [=] AMREX_GPU_DEVICE (int bin_index) noexcept
            {
                auto bin_begin = offsets[bin_index];
                auto bin_offset_hi = offsets[bin_index+1];
                auto bin_particle_count = static_cast<unsigned int>(bin_offset_hi - bin_begin);
                if (bin_particle_count <= 1) { return; }
                AMREX_ALWAYS_ASSERT(bin_particle_count <= max_bin_particles);

                unsigned int j = 0;
                for (unsigned int i = 0; i < max_bin_particles; i++) {
                    if (shuffle_perm_ptr[i] < bin_particle_count) {
                        inds_scratch_ptr[bin_begin+j] = inds[bin_begin+shuffle_perm_ptr[i]];
                        j++;
                    }
                }
                AMREX_ALWAYS_ASSERT(j == bin_particle_count);
                for (unsigned int i = 0; i < bin_particle_count; i++) {
                    inds[bin_begin + i] = inds_scratch_ptr[bin_begin + i];
                }
            });
            Gpu::synchronize();
        }
#else
        for (int bin_index = 0; bin_index < bins.numBins(); bin_index++) {
            std::shuffle( inds + offsets[bin_index],
                          inds + offsets[bin_index+1],
                          m_random_engine );
        }
#endif

        BL_PROFILE_VAR_STOP(shuffle_timer);

        const auto& press_arr = a_press_mf[grid].const_array();
        const auto& temp_fab_view = a_temp_mf[grid].const_array();
        const auto& humid_rho_arr = a_air_density_mf[grid].const_array();
        const auto& vapor_arr = a_vapor_mix[grid].const_array();
        auto zheight_fn = (*phys_z_nodes)[grid].array();

        DropPairKernels<ParticleReal,AMREX_SPACEDIM> collision_kernel{};

        Gpu::Buffer<ParticleReal> collision_tally_buf({0});
        auto collision_tally_ptr = collision_tally_buf.data();

        Gpu::DeviceVector<int> collision_mate_idx, collected_flags, particles_per_bin;
        Gpu::DeviceVector<ParticleReal> collision_rate, collision_remainder, bin_recip_volumes;
        particles_per_bin.resize(np);
        collision_mate_idx.resize(np);
        collected_flags.resize(np);
        collision_rate.resize(np);
        collision_remainder.resize(np);
        if (dz_varies) { bin_recip_volumes.resize(np); }
        auto particles_per_bin_ptr = particles_per_bin.data();
        auto collision_mate_idx_ptr = collision_mate_idx.data();
        auto collected_flags_ptr = collected_flags.data();
        auto collision_rate_ptr = collision_rate.data();
        auto collision_remainder_ptr = collision_remainder.data();
        auto bin_recip_volumes_ptr = bin_recip_volumes.data();
        ParallelFor( np, [=] AMREX_GPU_DEVICE (int i) noexcept
        {
            particles_per_bin_ptr[i] = 0;
            collision_mate_idx_ptr[i] = -1;
            collected_flags_ptr[i] = -1;
            collision_rate_ptr[i] = ParticleReal(zero);
            collision_remainder_ptr[i] = ParticleReal(zero);
            if (dz_varies) { bin_recip_volumes_ptr[i] = bin_volume_recip; }
        });
        const DropCellGeometry zone_volume{dx, zheight_fn, dz_varies};
        Gpu::synchronize();

        BL_PROFILE_VAR("CloudDropPC::ApplyCollisions::MCPairing", pairing_timer);

        ParallelFor( bins.numBins(), [=] AMREX_GPU_DEVICE (int bin_index) noexcept
        {
            auto bin_begin = offsets[bin_index];
            auto bin_offset_hi = offsets[bin_index+1];
            auto bin_particle_count = bin_offset_hi - bin_begin;
            if (bin_particle_count <= 1) { return; }

            ParticleReal bin_recip_vol = bin_volume_recip;
            if (dz_varies) {
                Box tbx;
                const IntVect iv = getParticleCell(pstruct_ptr[inds[bin_begin]], plo, dxi, domain);
                getTileIndex(iv, box, true, bin_size, tbx);
                Real bin_volume = zero;
                const auto lo = lbound(tbx);
                const auto hi = ubound(tbx);
                for (int k = lo.z; k <= hi.z; ++k) {
                    for (int j = lo.y; j <= hi.y; ++j) {
                        for (int ii = lo.x; ii <= hi.x; ++ii) {
                            bin_volume += zone_volume(ii, j, k);
                        }
                    }
                }
                bin_recip_vol = static_cast<ParticleReal>(one/bin_volume);
            }

            for (int p = 0; p < bin_particle_count/2; p++) {
                auto pi = inds[bin_begin+p];
                auto pj = inds[bin_offset_hi-1-p];

                if (pi == pj) { continue; }
                if (ptrs.live_tag_ptr[pi] == 0) { continue; }
                if (ptrs.live_tag_ptr[pj] == 0) { continue; }
                if (ptrs.weight_ptr[pi] == 0) { continue; }
                if (ptrs.weight_ptr[pj] == 0) { continue; }

                particles_per_bin_ptr[pi] = particles_per_bin_ptr[pj] = bin_particle_count;
                if (dz_varies) { bin_recip_volumes_ptr[pi] = bin_recip_volumes_ptr[pj] = bin_recip_vol; }
                collision_mate_idx_ptr[pi] = pj;
                collision_mate_idx_ptr[pj] = pi;

                int i = -1, j = -1;
                if (ptrs.weight_ptr[pi] >= ptrs.weight_ptr[pj]) { i = pi; j = pj; }
                else                              { i = pj; j = pi; }
                collected_flags_ptr[i] = 1;
                collected_flags_ptr[j] = 0;
            }
        } );
        Gpu::synchronize();

        BL_PROFILE_VAR_STOP(pairing_timer);

        BL_PROFILE_VAR("CloudDropPC::ApplyCollisions::CollisionCalc", collision_calc_timer);

        ParallelForRNG( np, [=] AMREX_GPU_DEVICE (int i, RandomEngine const& rng_engine) noexcept
        {
            if (collision_mate_idx_ptr[i] < 0) { return; }
            if (!collected_flags_ptr[i]) { return; }

            int pi = i;
            int pj = collision_mate_idx_ptr[i];
            AMREX_ALWAYS_ASSERT(ptrs.weight_ptr[pi] >= ptrs.weight_ptr[pj]);

            auto vertical_drop_velocity = [&] (int p) -> ParticleReal
            {
                return (kernel_velocity_type == CloudDropRelativeVelocityType::term_fall_vel)
                       ? -ptrs.fall_speed_ptr[p]
                       :  ptrs.vel_comp_ptrs[AMREX_SPACEDIM-1][p] - ptrs.fall_speed_ptr[p];
            };

            auto phase_first = drop_phase(pi, water_species_idx, ice_species_idx, ptrs.species_mass_ptrs);
            auto phase_second = drop_phase(pj, water_species_idx, ice_species_idx, ptrs.species_mass_ptrs);
            if (phase_first == DropletPhase::mixed) { phase_first = DropletPhase::ice; }
            if (phase_second == DropletPhase::mixed) { phase_second = DropletPhase::ice; }

            ParticleReal kernel_value = ParticleReal(zero);
            if ((phase_first == DropletPhase::water) && (phase_second == DropletPhase::water)) {


                if (kernel_model == DropMergeKernelKind::additive_sum_kernel) {

                    kernel_value = collision_kernel.additive_sum_kernel(ptrs.radius_field_ptr[pi],ptrs.radius_field_ptr[pj]);

                } else {

                    ParticleReal v_i[AMREX_SPACEDIM], v_j[AMREX_SPACEDIM];
                    ParticleReal x_i[AMREX_SPACEDIM], x_j[AMREX_SPACEDIM];

                    ParticleType& p_i = pstruct_ptr[pi];
                    ParticleType& p_j = pstruct_ptr[pj];
                    for (int d = 0; d < AMREX_SPACEDIM; d++) {
                        x_i[d] = p_i.pos(d);
                        x_j[d] = p_j.pos(d);
                    }

                    if (kernel_velocity_type == CloudDropRelativeVelocityType::term_fall_vel) {
                        for (int d = 0; d < AMREX_SPACEDIM; d++) {
                            v_i[d] = ParticleReal(zero);
                            v_j[d] = ParticleReal(zero);
                        }
                        v_i[AMREX_SPACEDIM-1] = -ptrs.fall_speed_ptr[pi];
                        v_j[AMREX_SPACEDIM-1] = -ptrs.fall_speed_ptr[pj];
                    } else {
                        for (int d = 0; d < AMREX_SPACEDIM; d++) {
                            v_i[d] = ptrs.vel_comp_ptrs[d][pi];
                            v_j[d] = ptrs.vel_comp_ptrs[d][pj];
                        }
                        v_i[AMREX_SPACEDIM-1] -= ptrs.fall_speed_ptr[pi];
                        v_j[AMREX_SPACEDIM-1] -= ptrs.fall_speed_ptr[pj];
                    }

                    if (kernel_model == DropMergeKernelKind::gravity_collision_kernel) {
                        kernel_value = collision_kernel.gravity_collision_kernel(ptrs.radius_field_ptr[pi],ptrs.radius_field_ptr[pj],v_i,v_j,x_i,x_j,kernel_velocity_type);
                    } else if (kernel_model == DropMergeKernelKind::efficiency_collision_kernel) {
                        kernel_value = collision_kernel.efficiency_collision_kernel(ptrs.radius_field_ptr[pi],ptrs.radius_field_ptr[pj],v_i,v_j,x_i,x_j,kernel_velocity_type);
                    } else if (kernel_model == DropMergeKernelKind::table_collision_kernel) {
                        kernel_value = collision_kernel.table_collision_kernel(ptrs.radius_field_ptr[pi],ptrs.radius_field_ptr[pj],v_i,v_j,x_i,x_j,kernel_velocity_type);
                    } else if (kernel_model == DropMergeKernelKind::geometric) {
                        kernel_value = collision_kernel.geometric(ptrs.radius_field_ptr[pi],ptrs.radius_field_ptr[pj],v_i,v_j,x_i,x_j,kernel_velocity_type);
                    }

                    if (kernel_value < 0.0) {
                        amrex::Abort("Invalid value for kernel_value");
                    }
                }

            } else if ((phase_first == DropletPhase::ice) && (phase_second == DropletPhase::ice) && (ice_species_idx >= 0)) {


                const ParticleReal vert_vel_i = vertical_drop_velocity(pi);
                auto a_i = ptrs.a_ptr[pi];
                auto c_i = ptrs.c_ptr[pi];
                auto ice_density_i = ice_particle_density(a_i, c_i, ptrs.species_mass_ptrs[ice_species_idx][pi]);
                auto max_radius_i = std::max(a_i, c_i);
                auto k_i = std::exp(-collision_kernel.shape_coeff * c_i/a_i);
                auto proj_area_i = PI * a_i * max_radius_i * std::pow(ice_density_i/ice_sp_density, k_i);

                const ParticleReal vert_vel_j = vertical_drop_velocity(pj);

                auto a_j = ptrs.a_ptr[pj];
                auto c_j = ptrs.c_ptr[pj];
                auto ice_density_j = ice_particle_density(a_j, c_j, ptrs.species_mass_ptrs[ice_species_idx][pj]);
                auto max_radius_j = std::max(a_j, c_j);
                auto k_j = std::exp(-collision_kernel.shape_coeff * c_j/a_j);
                auto proj_area_j = PI * a_j * max_radius_j * std::pow(ice_density_j/ice_sp_density, k_j);

                const ParticleReal dvz = std::sqrt((vert_vel_i-vert_vel_j)*(vert_vel_i-vert_vel_j));

                kernel_value = ice_collect_efficiency * (std::sqrt(proj_area_i)+std::sqrt(proj_area_j))*(std::sqrt(proj_area_i)+std::sqrt(proj_area_j)) * dvz;

            } else if (ice_species_idx >= 0) {

                AMREX_ALWAYS_ASSERT(    ((phase_first == DropletPhase::ice) && (phase_second == DropletPhase::water))
                                     || ((phase_first == DropletPhase::water) && (phase_second == DropletPhase::ice)) );

                int local_water_idx = -1, local_ice_idx = -1;
                if (phase_first == DropletPhase::water) { local_water_idx = pi; local_ice_idx = pj; }
                else { local_water_idx = pj; local_ice_idx = pi; }

                const ParticleReal vert_vel_w = vertical_drop_velocity(local_water_idx);
                auto r_w = ptrs.radius_field_ptr[local_water_idx];

                const ParticleReal vert_vel_i = vertical_drop_velocity(local_ice_idx);
                auto a_i = ptrs.a_ptr[local_ice_idx];
                auto c_i = ptrs.c_ptr[local_ice_idx];
                auto ice_density_i = ice_particle_density(a_i, c_i, ptrs.species_mass_ptrs[ice_species_idx][local_ice_idx]);
                auto eq_radius_i = std::cbrt(a_i*a_i*c_i);
                auto max_radius_i = std::max(a_i, c_i);

                ParticleType& ice_particle = pstruct_ptr[local_ice_idx];
                AMREX_ALWAYS_ASSERT(!ATMSIM::Interpolation::stencilBeyondZ(ice_particle, plo, dxi, zheight_fn));
                constexpr int nf = static_cast<int>(TempRhoFieldSlots::FIELD_COUNT);
                ParticleReal fv[nf];
                const Array4<const Real> fa[nf] = {
                    temp_fab_view, humid_rho_arr
                };
                ATMSIM::Interpolation::sampleFields(
                    ice_particle, plo, dxi, fa, fv, nf
                );
                const auto temperature   = fv[static_cast<int>(TempRhoFieldSlots::temperature)];
                const auto air_density = fv[static_cast<int>(TempRhoFieldSlots::air_density)];

                auto mu = airViscosity(temperature);

                const ParticleReal dvz = std::sqrt((vert_vel_i-vert_vel_w)*(vert_vel_i-vert_vel_w));

                if (std::abs(vert_vel_w) > std::abs(vert_vel_i)) {


                    auto radius_ratio = eq_radius_i / r_w;
                    auto Re = air_density * (2.0*r_w) * std::abs(vert_vel_w) / mu;
                    auto Kn = collision_kernel.gas_mean_free_path_ref / (2.0*eq_radius_i);
                    auto slip_factor = 1.0 + Kn * (collision_kernel.knudsen_coeff_a + collision_kernel.knudsen_coeff_b * std::exp(-collision_kernel.knudsen_coeff_c/Kn));
                    auto St = radius_ratio*radius_ratio * ice_density_i * Re * slip_factor / (9.0*air_density);

                    kernel_value = collision_kernel.collision_efficiency_fit(radius_ratio, Re, St);

                    kernel_value *= (PI * (r_w+a_i) * (r_w+max_radius_i) * dvz);

                } else {


                    auto radius_ratio = r_w / eq_radius_i;
                    auto Re = air_density * 2*max_radius_i * std::abs(vert_vel_i) / mu;
                    auto mixing_frac = std::abs((vert_vel_i - vert_vel_w) * vert_vel_w) / (max_radius_i * GRAVITY_ACCEL);

                    kernel_value = collision_kernel.collision_efficiency_fit(radius_ratio, Re, mixing_frac);

                    auto aspect_ratio_i = c_i / a_i;
                    if (aspect_ratio_i < 1.0) {
                        auto tmp = collision_kernel.RimingEff_Plate(Re, mixing_frac);
                        kernel_value = aspect_ratio_i*kernel_value + (1.0-aspect_ratio_i)*tmp;
                    } else {
                        auto col_reynolds = air_density * (2*a_i) * std::abs(vert_vel_i) / mu;
                        auto tmp = collision_kernel.RimingEff_Column(col_reynolds, mixing_frac);
                        kernel_value = (1.0/aspect_ratio_i)*kernel_value + (1.0-(1.0/aspect_ratio_i))*tmp;
                    }

                    auto base_area_i = PI * a_i * max_radius_i;
                    auto k_i = std::exp(-collision_kernel.shape_coeff * aspect_ratio_i);
                    auto proj_area_i = base_area_i * std::pow(ice_density_i/ice_sp_density, k_i);

                    kernel_value *= ( (PI*(r_w+a_i)*(r_w+max_radius_i) - (base_area_i-proj_area_i)) * dvz);
                }

            }

            if (use_brownian_kernel) {

                ParticleReal pressure = ParticleReal(zero), temperature = ParticleReal(zero);
                {
                    ParticleType& first_particle = pstruct_ptr[pi];
                    auto iv = getParticleCell(first_particle, plo, dxi, domain);
                    pressure = press_arr(iv[0],iv[1],iv[2],0);
                    temperature = temp_fab_view(iv[0],iv[1],iv[2],0);
                }

                ParticleReal drop_mass_1 = ParticleReal(zero),
                             drop_mass_2 = ParticleReal(zero);
                for (int ia = 0; ia < aerosol_total; ia++) {
                    drop_mass_1 += ptrs.aerosol_mass_ptrs[ia][pi];
                    drop_mass_2 += ptrs.aerosol_mass_ptrs[ia][pj];
                }
                for (int ia = 0; ia < species_total; ia++) {
                    drop_mass_1 += ptrs.species_mass_ptrs[ia][pi];
                    drop_mass_2 += ptrs.species_mass_ptrs[ia][pj];
                }

                auto eff_radius_1 = drop_eff_radius( pi, water_species_idx,
                                                    liquid_rho_val,
                                                    species_total, aerosol_total,
                                                    ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                                                    ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs,
                                                    ptrs.species_density_arr, ptrs.aerosol_density_arr );
                auto eff_radius_2 = drop_eff_radius( pj, water_species_idx,
                                                    liquid_rho_val,
                                                    species_total, aerosol_total,
                                                    ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                                                    ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs,
                                                    ptrs.species_density_arr, ptrs.aerosol_density_arr );

                auto k_diffusion = collision_kernel.brownian_coag_kernel( eff_radius_1,
                                                                eff_radius_2,
                                                                drop_mass_1,
                                                                drop_mass_2,
                                                                pressure,
                                                                temperature );
                if (k_diffusion < ParticleReal(zero)) {
                    amrex::Abort("Invalid value for k_diffusion");
                }

                kernel_value += k_diffusion;
            }


            auto pair_probability = kernel_value*(dz_varies ? bin_recip_volumes_ptr[i] : bin_volume_recip);
            auto weighted_pair_prob = std::max(ptrs.weight_ptr[pi],ptrs.weight_ptr[pj])*pair_probability;

            auto ns = static_cast<ParticleReal>(particles_per_bin_ptr[i]);
            auto scaling_factor = half_value*ns*(ns-1)/std::floor(half_value*ns);
            auto scaled_pair_prob = weighted_pair_prob * scaling_factor;

            auto gamma = sample_merge_count ( rng_engine, static_cast<Real>(scaled_pair_prob*a_step_size) );
            if (gamma > 0) {
                amrex::Gpu::Atomic::Add(collision_tally_ptr, gamma);
                collision_rate_ptr[pi] = std::min(gamma,std::floor(ptrs.weight_ptr[pi]/ptrs.weight_ptr[pj]));
                collision_rate_ptr[pj] = collision_rate_ptr[pi];
                collision_remainder_ptr[pi] = ptrs.weight_ptr[pi] - collision_rate_ptr[pi]*ptrs.weight_ptr[pj];
                collision_remainder_ptr[pj] = collision_remainder_ptr[pi];
            } else {
                collision_mate_idx_ptr[pi] = -1;
                collision_mate_idx_ptr[pj] = -1;
            }

        } );
        Gpu::synchronize();
        total_collision_count += static_cast<Real>(*(collision_tally_buf.copyToHost()));

        massRate<ParticleReal> droplet_growth_model{ static_cast<ParticleReal>(material_props_core.m_vaporization_heat),
                                 static_cast<ParticleReal>(therm_cond_const),
                                 static_cast<ParticleReal>(material_props_core.m_vapor_gas_const),
                                 static_cast<ParticleReal>(material_props_core.m_mass_density) };

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor( np, [=] AMREX_GPU_DEVICE (int i)
        {
            const auto j = collision_mate_idx_ptr[i];
            if (j < 0) { return; }

            auto phase_first = drop_phase(i, water_species_idx, ice_species_idx, ptrs.species_mass_ptrs);
            auto phase_second = drop_phase(j, water_species_idx, ice_species_idx, ptrs.species_mass_ptrs);
            if (phase_first == DropletPhase::mixed) { phase_first = DropletPhase::ice; }
            if (phase_second == DropletPhase::mixed) { phase_second = DropletPhase::ice; }

            if ((phase_first == DropletPhase::water) && (phase_second == DropletPhase::water)) {

                merge_drop_pair_attribs( i, j,
                                     collected_flags_ptr,
                                     collision_rate_ptr,
                                     collision_remainder_ptr,
                                     ptrs.particle_mass_ptr,
                                     ptrs.radius_field_ptr,
                                     ptrs.freezing_temp_ptr,
                                     ptrs.weight_ptr,
                                     species_total,
                                     ptrs.species_mass_ptrs,
                                     aerosol_total,
                                     ptrs.aerosol_mass_ptrs );

            } else if ((phase_first == DropletPhase::ice) && (phase_second == DropletPhase::ice) && (ice_species_idx >= 0)) {

                merge_ice_pair_attribs( i, j,
                                     ice_species_idx,
                                     ice_sp_density,
                                     10.0,
                                     collected_flags_ptr,
                                     collision_rate_ptr,
                                     collision_remainder_ptr,
                                     ptrs.freezing_temp_ptr,
                                     ptrs.a_ptr,
                                     ptrs.c_ptr,
                                     ptrs.rime_mass_ptr,
                                     ptrs.monomer_count_ptr,
                                     ptrs.weight_ptr,
                                     species_total,
                                     ptrs.species_mass_ptrs,
                                     aerosol_total,
                                     ptrs.aerosol_mass_ptrs );

            } else if (ice_species_idx >= 0) {

                AMREX_ALWAYS_ASSERT(    ((phase_first == DropletPhase::ice) && (phase_second == DropletPhase::water))
                                     || ((phase_first == DropletPhase::water) && (phase_second == DropletPhase::ice)) );

                ParticleType& ice_particle = pstruct_ptr[(phase_first == DropletPhase::ice) ? i : j];
                AMREX_ALWAYS_ASSERT(!ATMSIM::Interpolation::stencilBeyondZ(ice_particle, plo, dxi, zheight_fn));
                constexpr int nf = static_cast<int>(FullFieldSlots::FIELD_COUNT);
                ParticleReal fv[nf];
                const Array4<const Real> fa[nf] = {
                    temp_fab_view, press_arr, humid_rho_arr, vapor_arr
                };
                ATMSIM::Interpolation::sampleFields(
                    ice_particle, plo, dxi, fa, fv, nf
                );
                const auto temperature   = fv[static_cast<int>(FullFieldSlots::temperature)];
                const auto pressure      = fv[static_cast<int>(FullFieldSlots::pressure)];
                const auto air_density = fv[static_cast<int>(FullFieldSlots::air_density)];
                const auto qv            = fv[static_cast<int>(FullFieldSlots::qv)];
                auto molecular_diffusivity = material_props_core.molecularDiffusivity(temperature, pressure);

                merge_rime_pair_attribs( i, j,
                                     water_species_idx, ice_species_idx,
                                     liquid_rho_val, ice_sp_density,
                                     collected_flags_ptr,
                                     collision_rate_ptr,
                                     collision_remainder_ptr,
                                     phase_first, phase_second,
                                     ptrs.vel_comp_ptrs,
                                     ptrs.fall_speed_ptr,
                                     ptrs.radius_field_ptr,
                                     ptrs.freezing_temp_ptr,
                                     ptrs.a_ptr,
                                     ptrs.c_ptr,
                                     ptrs.rime_mass_ptr,
                                     ptrs.monomer_count_ptr,
                                     ptrs.weight_ptr,
                                     temperature,
                                     air_density,
                                     pressure,
                                     qv,
                                     molecular_diffusivity,
                                     droplet_growth_model,
                                     species_total,
                                     ptrs.species_mass_ptrs,
                                     aerosol_total,
                                     ptrs.aerosol_mass_ptrs,
                                     saturation_formula );
            }

        } );
        Gpu::synchronize();

        ParallelFor( np, [=] AMREX_GPU_DEVICE (int i)
        {
            CloudDropPC::refreshDropAttributes(
                i, ptrs.radius_field_ptr, ptrs.particle_mass_ptr, water_species_idx, liquid_rho_val,
                species_total, aerosol_total, ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs, ptrs.species_density_arr, ptrs.aerosol_density_arr);
        } );
        Gpu::synchronize();

        BL_PROFILE_VAR_STOP(collision_calc_timer);
    });

    ParallelDescriptor::ReduceRealSum(  &total_collision_count,
                                        1,
                                        ParallelDescriptor::IOProcessorNumber() );

    Print() << "CloudDropPC(" << m_name << "): "
            << "number of collisions = " << total_collision_count << "\n";
}

