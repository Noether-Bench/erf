
#ifndef ATMSIM_SUPERDROPLET_PC_PROCESS_H_
#define ATMSIM_SUPERDROPLET_PC_PROCESS_H_


#include "ATMSIM_DropPCDefinitions.H"
#include <AMReX_GpuContainers.H>
#include <AMReX_Particles.H>

namespace DropletProcess {

using namespace amrex;
using namespace CloudDropPCDefn;

struct ParticleFieldPtrs {
    int num_particles{0};

    ParticleReal* particle_mass_ptr{nullptr};
    ParticleReal* radius_field_ptr{nullptr};
    int* live_tag_ptr{nullptr};

    GpuArray<ParticleReal*, AMREX_SPACEDIM> vel_comp_ptrs{nullptr, nullptr, nullptr};
    ParticleReal* fall_speed_ptr{nullptr};
    ParticleReal* weight_ptr{nullptr};

    ParticleReal* freezing_temp_ptr{nullptr};
    ParticleReal* a_ptr{nullptr};
    ParticleReal* c_ptr{nullptr};
    ParticleReal* rime_mass_ptr{nullptr};
    ParticleReal* monomer_count_ptr{nullptr};

    DropSpeciesMassPtrs species_mass_ptrs{};
    DropAerosolMassPtrs aerosol_mass_ptrs{};

    const ParticleReal* species_density_arr{nullptr};
    const int* species_solubility_arr{nullptr};
    const ParticleReal* species_ion_arr{nullptr};
    const ParticleReal* species_mw_arr{nullptr};
    const int* species_ice_nuc_arr{nullptr};

    const ParticleReal* aerosol_density_arr{nullptr};
    const int* aerosol_solubility_arr{nullptr};
    const ParticleReal* aerosol_ion_arr{nullptr};
    const ParticleReal* aerosol_mw_arr{nullptr};
    const int* aero_ice_nuc_arr{nullptr};
};

struct ProcessSetup {
    GpuArray<Real, AMREX_SPACEDIM> plo;
    GpuArray<Real, AMREX_SPACEDIM> phi;
    GpuArray<Real, AMREX_SPACEDIM> dxi;
    GpuArray<Real, AMREX_SPACEDIM> dx;
    GpuArray<int, AMREX_SPACEDIM> is_periodic;
    Box domain;
    Real cell_volume{0.0};

    int n_species{0};
    int num_aerosol_kinds{0};
    int water_idx{-1};
    int ice_idx{-1};

    ParticleReal liquid_rho_val{0.0};
    ParticleReal ice_sp_density{0.0};
};

}

#endif
