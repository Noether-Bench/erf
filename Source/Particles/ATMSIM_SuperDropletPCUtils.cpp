#include "ATMSIM_CloudDropPC.H"
#include <AtmSimPCParticleToMesh.H>
#include <AMReX_DenseBins.H>
#include <AMReX_Scan.H>
#include <AMReX_Reduce.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Particles.H>
#include <AMReX_ParticleUtil.H>


using namespace amrex;
using namespace CloudDropPCDefn;
using DropConstTileData = typename CloudDropPC::ParticleTileType::ConstParticleTileDataType;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int radiusBinIndex (amrex::ParticleReal r, amrex::ParticleReal log_radius_min,
                           amrex::ParticleReal inv_log_span, int nbins)
{
    if (inv_log_span <= amrex::ParticleReal(0) || r <= amrex::ParticleReal(0)) { return 0; }
    int b = static_cast<int>((std::log(r) - log_radius_min) * inv_log_span);
    return amrex::min(amrex::max(b, 0), nbins-1);
}

void CloudDropPC::setupDeviceProperties ()
{
    if (m_device_props_ready) return;

    const int species_total = static_cast<int>(m_species_material.size());
    const int aerosol_total = static_cast<int>(m_aerosol_material.size());

    m_species_density.resize(species_total);
    m_species_solubility.resize(species_total);
    m_species_ionization.resize(species_total);
    m_species_mol_weight.resize(species_total);
    m_species_is_INP.resize(species_total);
    m_aerosol_density.resize(aerosol_total);
    m_aerosol_solubility.resize(aerosol_total);
    m_aerosol_ionization.resize(aerosol_total);
    m_aerosol_mol_weight.resize(aerosol_total);
    m_aerosol_is_INP.resize(aerosol_total);

    amrex::Vector<ParticleReal> species_density_h(species_total), species_ionization_h(species_total), species_mol_weight_h(species_total);
    amrex::Vector<int> species_solubility_h(species_total), species_nucleator_h(species_total);
    amrex::Vector<ParticleReal> aerosol_density_h(aerosol_total), aerosol_ionization_h(aerosol_total), aerosol_mol_weight_h(aerosol_total);
    amrex::Vector<int> aerosol_solubility_h(aerosol_total), aerosol_nucleator_h(aerosol_total);

    for (int i = 0; i < species_total; i++) {
        species_density_h[i] = m_species_material[i]->m_mass_density;
        species_solubility_h[i] = static_cast<int>(m_species_material[i]->m_solubility_flag);
        species_ionization_h[i] = m_species_material[i]->m_ion_count;
        species_mol_weight_h[i] = m_species_material[i]->m_molar_mass;
        species_nucleator_h[i] = static_cast<int>(m_species_material[i]->m_is_ice_nucleus);
    }
    for (int i = 0; i < aerosol_total; i++) {
        aerosol_density_h[i] = m_aerosol_material[i]->m_mass_density;
        aerosol_solubility_h[i] = static_cast<int>(m_aerosol_material[i]->m_solubility_flag);
        aerosol_ionization_h[i] = m_aerosol_material[i]->m_ion_count;
        aerosol_mol_weight_h[i] = m_aerosol_material[i]->m_molar_mass;
        aerosol_nucleator_h[i] = static_cast<int>(m_aerosol_material[i]->m_is_ice_nucleus);
    }

    if (species_total > 0) {
        Gpu::copy(Gpu::hostToDevice, species_density_h.begin(), species_density_h.end(), m_species_density.begin());
        Gpu::copy(Gpu::hostToDevice, species_solubility_h.begin(), species_solubility_h.end(), m_species_solubility.begin());
        Gpu::copy(Gpu::hostToDevice, species_ionization_h.begin(), species_ionization_h.end(), m_species_ionization.begin());
        Gpu::copy(Gpu::hostToDevice, species_mol_weight_h.begin(), species_mol_weight_h.end(), m_species_mol_weight.begin());
        Gpu::copy(Gpu::hostToDevice, species_nucleator_h.begin(), species_nucleator_h.end(), m_species_is_INP.begin());
    }
    if (aerosol_total > 0) {
        Gpu::copy(Gpu::hostToDevice, aerosol_density_h.begin(), aerosol_density_h.end(), m_aerosol_density.begin());
        Gpu::copy(Gpu::hostToDevice, aerosol_solubility_h.begin(), aerosol_solubility_h.end(), m_aerosol_solubility.begin());
        Gpu::copy(Gpu::hostToDevice, aerosol_ionization_h.begin(), aerosol_ionization_h.end(), m_aerosol_ionization.begin());
        Gpu::copy(Gpu::hostToDevice, aerosol_mol_weight_h.begin(), aerosol_mol_weight_h.end(), m_aerosol_mol_weight.begin());
        Gpu::copy(Gpu::hostToDevice, aerosol_nucleator_h.begin(), aerosol_nucleator_h.end(), m_aerosol_is_INP.begin());
    }

    m_device_props_ready = true;
}

void CloudDropPC::refreshDeviceProperties ()
{
    m_device_props_ready = false;
    setupDeviceProperties();
}

void CloudDropPC::computeMeshField ( const std::string& a_field_name,
                                     MultiFab&          a_mf,
                                     const MultiFab&    a_nodal_z_coords,
                                     const int          a_lev) const
{
    BL_PROFILE("CloudDropPC::computeMeshField()");
    a_mf.setVal(0.0);

    if (a_field_name == "number_density") {
        dropletConcentration(a_mf, a_nodal_z_coords, a_lev); return;
    }
    if (a_field_name == "sd_number_density") {
        SuperDropletCountDensity(a_mf, a_nodal_z_coords, a_lev); return;
    }
    if (a_field_name == "mass_density") {
        particleMassDensity(a_mf, a_nodal_z_coords, a_lev); return;
    }
    if (a_field_name == "radius") {
        meanRadius(a_mf, a_nodal_z_coords, a_lev); return;
    }

    const std::string water_label = getEnumNameString(m_species_material[m_water_slot]->m_name);
    if (a_field_name == "mass_density_" + water_label) {
        speciesPartialDensity(a_mf, a_nodal_z_coords, a_lev, m_water_slot); return;
    }
    if (a_field_name == "mass_flux_x_" + water_label) {
        speciesPartialFlux(a_mf, a_nodal_z_coords, a_lev, m_water_slot, 0); return;
    }
    if (a_field_name == "mass_flux_y_" + water_label) {
        speciesPartialFlux(a_mf, a_nodal_z_coords, a_lev, m_water_slot, 1); return;
    }
    if (a_field_name == "mass_flux_z_" + water_label) {
        speciesPartialFlux(a_mf, a_nodal_z_coords, a_lev, m_water_slot, 2); return;
    }

    if (a_field_name == "mass_flux_x") { massTransport(a_mf, a_nodal_z_coords, a_lev, 0); return; }
    if (a_field_name == "mass_flux_y") { massTransport(a_mf, a_nodal_z_coords, a_lev, 1); return; }
    if (a_field_name == "mass_flux_z") { massTransport(a_mf, a_nodal_z_coords, a_lev, 2); return; }

    for (int i = 0; i < m_num_kinds; i++) {
        const std::string name = getEnumNameString(m_species_material[i]->m_name);
        if (a_field_name == "species_mass_density_" + name) {
            speciesPartialDensity(a_mf, a_nodal_z_coords, a_lev, i); return;
        }
        if (a_field_name == "species_mass_flux_x_" + name) {
            speciesPartialFlux(a_mf, a_nodal_z_coords, a_lev, i, 0); return;
        }
        if (a_field_name == "species_mass_flux_y_" + name) {
            speciesPartialFlux(a_mf, a_nodal_z_coords, a_lev, i, 1); return;
        }
        if (a_field_name == "species_mass_flux_z_" + name) {
            speciesPartialFlux(a_mf, a_nodal_z_coords, a_lev, i, 2); return;
        }
    }

    for (int i = 0; i < m_num_aerosol_kinds; i++) {
        const std::string name = getEnumNameString(m_aerosol_material[i]->m_name);
        if (a_field_name == "aerosol_mass_density_" + name) {
            aerosolPartialDensity(a_mf, a_nodal_z_coords, a_lev, i); return;
        }
        if (a_field_name == "aerosol_mass_flux_x_" + name) {
            aerosolPartialFlux(a_mf, a_nodal_z_coords, a_lev, i, 0); return;
        }
        if (a_field_name == "aerosol_mass_flux_y_" + name) {
            aerosolPartialFlux(a_mf, a_nodal_z_coords, a_lev, i, 1); return;
        }
        if (a_field_name == "aerosol_mass_flux_z_" + name) {
            aerosolPartialFlux(a_mf, a_nodal_z_coords, a_lev, i, 2); return;
        }
    }
}

Real CloudDropPC::TotalNumberOfParticles ()
{
    BL_PROFILE("CloudDropPC::TotalNumberOfParticles()");
    Real count = ReduceSum(*this,
                           [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                           {
                                int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
                                auto ni = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                return static_cast<Real>(ai*ni);
                           });
    ParallelDescriptor::ReduceRealSum(&count, 1);
    return count;
}

Long CloudDropPC::DeactivatedDropletCount ()
{
    BL_PROFILE("CloudDropPC::DeactivatedDropletCount()");
    auto count = ReduceSum( *this,
                            [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Long
                            {
                                int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
                                if (ai == 0) { return Long(1); }
                                else         { return Long(0); }
                            } );
    ParallelDescriptor::ReduceLongSum(&count, 1);
    return count;
}

void CloudDropPC::SuperDropletCountDensity ( MultiFab& a_mf,
                                       const MultiFab& a_nodal_z_coords,
                                       int a_lev,
                                       const int a_comp ) const
{
    BL_PROFILE("CloudDropPC::SuperDropletCountDensity()");
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            return (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
        });
}

void CloudDropPC::dropletConcentration ( MultiFab& a_mf,
                                     const MultiFab& a_nodal_z_coords,
                                     int a_lev,
                                     const int a_comp ) const
{
    BL_PROFILE("CloudDropPC::dropletConcentration()");
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            return ai * physical_count;
        });
}

void CloudDropPC::particleMassDensity ( MultiFab& a_mf,
                                   const MultiFab& a_nodal_z_coords,
                                   const int& a_lev,
                                   const int& a_comp ) const
{
    BL_PROFILE("CloudDropPC::particleMassDensity()");
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto droplet_mass = ptd.m_rdata[DropRealFields::mass][i];
            return ai * physical_count * droplet_mass;
        });
}

void CloudDropPC::massTransport ( MultiFab& a_mf,
                                const MultiFab& a_nodal_z_coords,
                                int a_lev,
                                const int a_axis,
                                const int a_comp ) const
{
    BL_PROFILE("CloudDropPC::massTransport()");
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto droplet_mass = ptd.m_rdata[DropRealFields::mass][i];
            auto flux_velocity = ptd.m_rdata[DropRealFields::vx+a_axis][i];
            if (a_axis == 2) {
                flux_velocity -= ptd.m_runtime_rdata[DropRealSoA_RT::fall_speed_model][i];
            }
            return ai * physical_count * droplet_mass * flux_velocity;
        });
}

void CloudDropPC::aerosolPartialDensity ( MultiFab& a_mf,
                                          const MultiFab& a_nodal_z_coords,
                                          int a_lev,
                                          const int a_field_indices,
                                          const int a_comp ) const
{
    BL_PROFILE("CloudDropPC::aerosolPartialDensity()");
    const auto na = m_num_aerosol_kinds;
    const auto ns = m_num_kinds;
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto aerosol_mass_value = ptd.m_runtime_rdata[real_aerosol_idx(a_field_indices,na,ns)][i];
            return ai * physical_count * aerosol_mass_value;
        });
}

void CloudDropPC::aerosolPartialFlux ( MultiFab& a_mf,
                                       const MultiFab& a_nodal_z_coords,
                                       int a_lev,
                                       const int a_field_indices,
                                       const int a_axis,
                                       const int a_comp ) const
{
    BL_PROFILE("CloudDropPC::aerosolPartialFlux()");
    const auto na = m_num_aerosol_kinds;
    const auto ns = m_num_kinds;
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto aerosol_mass_value = ptd.m_runtime_rdata[real_aerosol_idx(a_field_indices,na,ns)][i];
            auto flux_velocity = ptd.m_rdata[DropRealFields::vx+a_axis][i];
            if (a_axis == 2) {
                flux_velocity -= ptd.m_runtime_rdata[DropRealSoA_RT::fall_speed_model][i];
            }
            return ai * physical_count * aerosol_mass_value * flux_velocity;
        });
}

void CloudDropPC::speciesPartialDensity ( MultiFab&  a_mf,
                                          const MultiFab& a_nodal_z_coords,
                                          int        a_lev,
                                          int        a_field_indices,
                                          const int  a_comp ) const
{
    BL_PROFILE("CloudDropPC::speciesPartialDensity()");
    const auto na = m_num_aerosol_kinds;
    const auto ns = m_num_kinds;
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto species_mass_value = ptd.m_runtime_rdata[real_species_idx(a_field_indices,na,ns)][i];
            return ai * physical_count * species_mass_value;
        }, a_field_indices != m_water_slot && a_field_indices != m_ice_slot);
}

void CloudDropPC::radiusBandDensity (MultiFab& a_mf, const MultiFab& a_nodal_z_coords, int a_lev, const Real a_rain_rad_lo, const Real a_rain_rad_hi, const int a_comp) const
{
    BL_PROFILE("CloudDropPC::radiusBandDensity()");
    const auto na = m_num_aerosol_kinds;
    const auto ns = m_num_kinds;
    const auto idx = m_water_slot;
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            auto radius = ptd.m_runtime_rdata[DropRealSoA_RT::radius][i];
            if ((radius < a_rain_rad_lo) || (radius >= a_rain_rad_hi)) {
                return ParticleReal(0);
            }
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto species_mass_value = ptd.m_runtime_rdata[real_species_idx(idx,na,ns)][i];
            return ai * physical_count * species_mass_value;
        });
}

void CloudDropPC::iceClassDensity (MultiFab& a_mf, const MultiFab& a_nodal_z_coords,
                                         int a_lev, IceClass a_ice_class,
                                         const Real a_rime_frac_limit, const int a_comp) const
{
    BL_PROFILE("CloudDropPC::iceClassDensity()");

    if (m_ice_slot < 0) { a_mf.setVal(0.0); return; }

    const auto na = m_num_aerosol_kinds;
    const auto ns = m_num_kinds;
    const auto idx = m_ice_slot;
    const auto category = a_ice_class;
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            auto mass = ptd.m_runtime_rdata[real_species_idx(idx,na,ns)][i];
            auto accreted_riming_mass = ptd.m_runtime_rdata[real_ice_rime_mass_idx(na,ns)][i];
            auto monomer_number = ptd.m_runtime_rdata[real_ice_monomer_count_idx(na,ns)][i];
            auto rime_ratio_raw = accreted_riming_mass / amrex::max(mass, std::numeric_limits<amrex::ParticleReal>::min());
            auto frac = (mass > amrex::ParticleReal(0) ? rime_ratio_raw : amrex::ParticleReal(0));

            bool include = false;
            switch (category) {
                case IceClass::Ice:
                    include = (frac < a_rime_frac_limit) && (monomer_number == 1);
                    break;
                case IceClass::Flake:
                    include = (frac < a_rime_frac_limit) && (monomer_number > 1);
                    break;
                case IceClass::Rimed:
                    include = (frac >= a_rime_frac_limit);
                    break;
                case IceClass::Total:
                    include = true;
                    break;
            }

            if (!include) { return amrex::ParticleReal(0); }

            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            return ai * physical_count * mass;
        });
}

void CloudDropPC::pristineIceDensity (MultiFab& a_mf, const MultiFab& a_nodal_z_coords,
                                 int a_lev, const Real a_rime_frac_limit, const int a_comp) const
{
    BL_PROFILE("CloudDropPC::pristineIceDensity()");
    iceClassDensity(a_mf, a_nodal_z_coords, a_lev, IceClass::Ice, a_rime_frac_limit, a_comp);
}

void CloudDropPC::aggregateIceDensity (MultiFab& a_mf, const MultiFab& a_nodal_z_coords,
                                  int a_lev, const Real a_rime_frac_limit, const int a_comp) const
{
    BL_PROFILE("CloudDropPC::aggregateIceDensity()");
    iceClassDensity(a_mf, a_nodal_z_coords, a_lev, IceClass::Flake, a_rime_frac_limit, a_comp);
}

void CloudDropPC::heavilyRimedIceDensity (MultiFab& a_mf, const MultiFab& a_nodal_z_coords,
                                     int a_lev, const Real a_rime_frac_limit, const int a_comp) const
{
    BL_PROFILE("CloudDropPC::heavilyRimedIceDensity()");
    iceClassDensity(a_mf, a_nodal_z_coords, a_lev, IceClass::Rimed, a_rime_frac_limit, a_comp);
}

void CloudDropPC::combinedIceDensity (MultiFab& a_mf, const MultiFab& a_nodal_z_coords,
                                      int a_lev, const int a_comp) const
{
    BL_PROFILE("CloudDropPC::combinedIceDensity()");
    iceClassDensity(a_mf, a_nodal_z_coords, a_lev, IceClass::Total, 0.0, a_comp);
}

void CloudDropPC::speciesPartialFlux ( MultiFab& a_mf,
                                       const MultiFab& a_nodal_z_coords,
                                       int a_lev,
                                       const int a_field_indices,
                                       const int a_axis,
                                       const int a_comp ) const
{
    BL_PROFILE("CloudDropPC::speciesPartialFlux()");
    const auto na = m_num_aerosol_kinds;
    const auto ns = m_num_kinds;
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto species_mass_value = ptd.m_runtime_rdata[real_species_idx(a_field_indices,na,ns)][i];
            auto flux_velocity = ptd.m_rdata[DropRealFields::vx+a_axis][i];
            if (a_axis == 2) {
                flux_velocity -= ptd.m_runtime_rdata[DropRealSoA_RT::fall_speed_model][i];
            }
            return ai * physical_count * species_mass_value * flux_velocity;
        });
}

void CloudDropPC::meanRadius (  MultiFab& a_mf,
                                        const MultiFab& a_nodal_z_coords,
                                        int a_lev,
                                        const int a_comp ) const
{
    BL_PROFILE("CloudDropPC::meanRadius()");

    MultiFab number_density(a_mf.boxArray(), a_mf.DistributionMap(), 1, a_mf.nGrowVect());
    dropletConcentration(number_density, a_nodal_z_coords, a_lev);

    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const DropConstTileData& ptd, int i) {
            int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
            auto physical_count = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
            auto radius = ptd.m_runtime_rdata[DropRealSoA_RT::radius][i];
            return ai * physical_count * radius;
        });

    for (MFIter mfi(a_mf); mfi.isValid(); ++mfi) {
        const auto& box = mfi.tilebox();
        auto src_field_arr = a_mf.array(mfi);
        const auto droplet_conc_arr = number_density.const_array(mfi);
        ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                          {
                              const Real nd = droplet_conc_arr(i,j,k,0);
                              const Real mean_radius = src_field_arr(i,j,k,a_comp) / amrex::max(nd, std::numeric_limits<Real>::min());
                              src_field_arr(i,j,k,a_comp) = (nd > 0) ? mean_radius : zero;
                          } );
    }
}

void CloudDropPC::SplitParticlesAtFinerLevel (int finest_level)
{
    BL_PROFILE("CloudDropPC::SplitParticlesAtFinerLevel()");

    if (!m_split_merge_on_regrid) { return; }
    if (finest_level < 1) { return; }

    constexpr int runtime_real_offset = DropRealFields::ncomps;
    constexpr int runtime_int_offset = DropIntFields::ncomps;
    const int multiplicity_idx   = runtime_real_offset + DropRealSoA_RT::droplet_weight;
    const int level_tag_idx = runtime_int_offset + DropIntSoA_RT::active;
    const int current_rank = ParallelDescriptor::MyProc();

    for (int lev = 1; lev <= finest_level; lev++) {

        const int self_tag_id = lev + 1;

        for (int source_level_tag = 1; source_level_tag < self_tag_id; source_level_tag++) {
            const int src_level_idx = source_level_tag - 1;

            IntVect cumulative_ratio = IntVect::TheUnitVector();
            for (int j = src_level_idx; j < lev; j++) {
                cumulative_ratio *= m_gdb->refRatio(j);
            }
            const int children_per_parent = AMREX_D_TERM(cumulative_ratio[0],
                                                  *cumulative_ratio[1],
                                                  *cumulative_ratio[2]);
            if (children_per_parent <= 1) { continue; }
            const int child_level_tag = self_tag_id;
            const int children_count = children_per_parent;
            const int src_tag = source_level_tag;

            const auto source_cell_size = m_gdb->Geom(src_level_idx).CellSizeArray();
            const auto source_prob_lo = m_gdb->Geom(src_level_idx).ProbLoArray();
            const auto source_inv_cell_size = m_gdb->Geom(src_level_idx).InvCellSizeArray();

            Long n_split_candidates         = 0;
            Long n_skipped_low_weight = 0;

            for (ParConstIterType pti(*this, lev); pti.isValid(); ++pti) {
                const auto& ptile = ParticlesAt(lev, pti);
                const auto& aos   = ptile.GetArrayOfStructs();
                int np = aos.numParticles();
                if (np == 0) { continue; }

                const auto* p_pbox = aos().data();
                const auto& soa    = ptile.GetStructOfArrays();
                const auto* weight_ptr   = soa.GetRealData(multiplicity_idx).data();
                const auto* live_tag_ptr = soa.GetIntData(level_tag_idx).data();

                n_split_candidates += static_cast<Long>(amrex::Reduce::Sum<int>(np,
                    [=] AMREX_GPU_DEVICE (int i) -> int {
                        return (p_pbox[i].id() > 0
                                && live_tag_ptr[i] == src_tag
                                && weight_ptr[i] >= static_cast<ParticleReal>(children_count)) ? 1 : 0;
                    }));
                n_skipped_low_weight += static_cast<Long>(amrex::Reduce::Sum<int>(np,
                    [=] AMREX_GPU_DEVICE (int i) -> int {
                        return (p_pbox[i].id() > 0
                                && live_tag_ptr[i] == src_tag
                                && weight_ptr[i] < static_cast<ParticleReal>(children_count)) ? 1 : 0;
                    }));
            }
            ParallelDescriptor::ReduceLongSum(n_split_candidates);
            ParallelDescriptor::ReduceLongSum(n_skipped_low_weight);

            Long n_created = n_split_candidates * (static_cast<Long>(children_per_parent) - 1);
            if (n_created == 0) {
                if (n_skipped_low_weight > 0) {
                    Print() << "SplitParticlesAtFinerLevel: L" << src_level_idx
                            << " -> L" << lev << " -- skipped "
                            << n_skipped_low_weight
                            << " particles with droplet_weight < "
                            << children_per_parent << "\n";
                }
                continue;
            }

            {
                size_t bytes_per_particle = sizeof(ParticleType)
                                   + static_cast<size_t>(NumRealComps()
                                       + NumRuntimeRealComps()) * sizeof(ParticleReal)
                                   + static_cast<size_t>(NumIntComps()
                                       + NumRuntimeIntComps()) * sizeof(int);
                size_t bytes_required = static_cast<size_t>(n_created) * bytes_per_particle;
#ifdef AMREX_USE_GPU
                size_t free_device_bytes = Gpu::Device::freeMemAvailable();
                if (bytes_required > static_cast<size_t>(static_cast<double>(free_device_bytes) * 0.8)) {
                    Print() << "WARNING: SplitParticlesAtFinerLevel: not enough GPU memory for L"
                            << src_level_idx << " -> L" << lev << ".  Need "
                            << bytes_required/(1024*1024) << " MB, available "
                            << free_device_bytes/(1024*1024) << " MB.  Skipping.\n";
                    continue;
                }
#endif
                amrex::ignore_unused(bytes_required);
            }

            const int sf = children_per_parent;

            for (ParIterType pti(*this, lev); pti.isValid(); ++pti) {
                auto& ptile = ParticlesAt(lev, pti);
                auto& aos   = ptile.GetArrayOfStructs();
                int np = aos.numParticles();
                if (np == 0) { continue; }

                Gpu::DeviceVector<int> split_select_d(np);
                auto* split_select_ptr = split_select_d.data();
                auto* p_pbox = aos().data();
                auto& soa = ptile.GetStructOfArrays();
                const auto* multiplicity_data   = soa.GetRealData(multiplicity_idx).data();
                const auto* level_tag_data = soa.GetIntData(level_tag_idx).data();

                amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
                    split_select_ptr[i] = (p_pbox[i].id() > 0
                                     && level_tag_data[i] == src_tag
                                     && multiplicity_data[i] >= static_cast<ParticleReal>(sf)) ? 1 : 0;
                });

                int n_split_in_tile = amrex::Reduce::Sum<int>(np,
                    [=] AMREX_GPU_DEVICE (int i) -> int { return split_select_ptr[i]; });
                if (n_split_in_tile == 0) { continue; }

                ParticleTileType src_tile;
                src_tile.define(NumRuntimeRealComps(), NumRuntimeIntComps());
                src_tile.resize(n_split_in_tile);
                amrex::filterParticles(src_tile, ptile, split_select_ptr, 0, 0, np);

                int n_clones = n_split_in_tile * (sf - 1);
                ParticleTileType clone_tile;
                clone_tile.define(NumRuntimeRealComps(), NumRuntimeIntComps());
                clone_tile.resize(n_clones);
                for (int c = 0; c < sf - 1; c++) {
                    amrex::copyParticles(clone_tile, src_tile, 0, c * n_split_in_tile, n_split_in_tile);
                }

                Long pid = ParticleType::NextID();
                ParticleType::NextID(pid + static_cast<Long>(n_clones));
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    static_cast<Long>(pid + n_clones) < LastParticleID,
                    "particle id overflow in SplitParticlesAtFinerLevel");

                auto& clone_records = clone_tile.GetArrayOfStructs();
                auto* clone_rec_p = clone_records().data();
                const Long first_new_id = pid;
                const int proc = current_rank;
                amrex::ParallelFor(n_clones, [=] AMREX_GPU_DEVICE (int i) {
                    clone_rec_p[i].id()  = static_cast<int>(first_new_id + i);
                    clone_rec_p[i].cpu() = proc;
                });

                auto& clone_fields = clone_tile.GetStructOfArrays();
                auto* clone_multiplicity = clone_fields.GetRealData(multiplicity_idx).data();

                const int nst = n_split_in_tile;
                const int kf  = children_per_parent;
                const auto local_src_cell_size  = source_cell_size;
                const auto local_src_prob_lo = source_prob_lo;
                const auto local_src_inv_cell_size = source_inv_cell_size;

                amrex::ParallelForRNG(n_clones,
                    [=] AMREX_GPU_DEVICE (int i, const amrex::RandomEngine& rng) {
                    for (int d = 0; d < AMREX_SPACEDIM; d++) {
                        int source_cell_idx = static_cast<int>(amrex::Math::floor(
                            (clone_rec_p[i].pos(d) - local_src_prob_lo[d]) * local_src_inv_cell_size[d]));
                        ParticleReal cell_lower = local_src_prob_lo[d] + source_cell_idx * local_src_cell_size[d];
                        ParticleReal cell_upper = cell_lower + local_src_cell_size[d];
                        ParticleReal u = amrex::Random(rng);
                        ParticleReal new_position = cell_lower + u * local_src_cell_size[d];
                        constexpr ParticleReal eps = ParticleReal(1.0e-10);
                        new_position = amrex::max(new_position, cell_lower + eps);
                        new_position = amrex::min(new_position, cell_upper - eps);
                        clone_rec_p[i].pos(d) = new_position;
                    }
                });

                amrex::ParallelFor(n_clones, [=] AMREX_GPU_DEVICE (int i) {
                    long xil  = static_cast<long>(clone_multiplicity[i] + ParticleReal(0.5));
                    long base = xil / kf;
                    long rem  = xil - base * kf;
                    int  p    = (i / nst) + 1;
                    clone_multiplicity[i] = static_cast<ParticleReal>(base + (p < rem ? 1 : 0));
                });

                auto* orig_multiplicity   = soa.GetRealData(multiplicity_idx).data();
                auto* orig_level_tag_p = soa.GetIntData(level_tag_idx).data();
                const int child_tag = child_level_tag;
                amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
                    if (!split_select_ptr[i]) { return; }
                    long xil  = static_cast<long>(orig_multiplicity[i] + ParticleReal(0.5));
                    long base = xil / kf;
                    long rem  = xil - base * kf;
                    orig_multiplicity[i]   = static_cast<ParticleReal>(base + (rem > 0 ? 1 : 0));
                    orig_level_tag_p[i]  = child_tag;
                });
                Gpu::synchronize();

                auto old_np = ptile.numParticles();
                ptile.resize(old_np + n_clones);
                amrex::copyParticles(ptile, clone_tile, 0, old_np, n_clones);

                auto* clone_level_tag_p = ptile.GetStructOfArrays()
                    .GetIntData(level_tag_idx).data();
                amrex::ParallelFor(n_clones, [=] AMREX_GPU_DEVICE (int i) {
                    clone_level_tag_p[old_np + i] = child_tag;
                });
            }

            Print() << "SplitParticlesAtFinerLevel: L" << src_level_idx
                    << " -> L" << lev << " split " << n_split_candidates
                    << " tag=" << source_level_tag << " particles by factor "
                    << children_per_parent
                    << " (created " << n_created << " new SDs)\n";
            if (n_skipped_low_weight > 0) {
                Print() << "  (skipped " << n_skipped_low_weight
                        << " particles with droplet_weight < "
                        << children_per_parent << ")\n";
            }
        }
    }
}

void CloudDropPC::MergeParticlesAtCoarserLevel (
    int a_lev,
    const amrex::BoxArray& a_previous_fine_grids,
    const amrex::IntVect& a_ref_ratio)
{
    BL_PROFILE("CloudDropPC::MergeParticlesAtCoarserLevel()");

    if (!m_split_merge_on_regrid) { return; }

    const int merge_group_size = AMREX_D_TERM(a_ref_ratio[0], *a_ref_ratio[1], *a_ref_ratio[2]);
    if (merge_group_size <= 1) { return; }
    if (a_previous_fine_grids.empty()) { return; }

    const int clev = a_lev - 1;
    AMREX_ALWAYS_ASSERT(clev >= 0);

    const auto& cba = ParticleBoxArray(clev);
    const auto& cdm = ParticleDistributionMap(clev);
    iMultiFab mask = makeFineMask(cba, cdm, a_previous_fine_grids, a_ref_ratio,
                                   0,  1);

    if (a_lev <= finestLevel()) {
        const BoxArray& new_fine_ba = ParticleBoxArray(a_lev);
        iMultiFab new_fine_mask = makeFineMask(cba, cdm, new_fine_ba, a_ref_ratio,
                                           0,  1);
        for (MFIter mfi(mask); mfi.isValid(); ++mfi) {
            auto old_mask_arr = mask[mfi].array();
            auto new_mask_arr = new_fine_mask[mfi].const_array();
            const Box& bx = mfi.validbox();
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (new_mask_arr(i,j,k)) { old_mask_arr(i,j,k) = 0; }
            });
        }
        Gpu::synchronize();
    }

    const auto& geom = m_gdb->Geom(clev);
    const auto plo    = geom.ProbLoArray();
    const auto dxi    = geom.InvCellSizeArray();
    const auto domain = geom.Domain();

    const int species_total = m_num_kinds;
    const int aerosol_total = m_num_aerosol_kinds;
    const int mf     = merge_group_size;
    const int n_radius_bins = (m_num_cloud_drops_per_cell >= 2) ? amrex::min(m_num_cloud_drops_per_cell, 256) : 60;
    const auto ctx   = assembleProcessContext(clev);
    const IntVect bin_size = {AMREX_D_DECL(1,1,1)};
    Long n_absorbed = 0;

    visitParticleTilesSerial(clev, ctx,
        [&](ParIterType&  , int grid, ParticleType* pstruct_ptr,
            const DropletProcess::ParticleFieldPtrs& ptrs,
            const DropletProcess::ProcessSetup&  )
    {
        const size_t np = static_cast<size_t>(ptrs.num_particles);
        if (np == 0) { return; }

        Box box = mask[grid].box();
        int ntiles = numTilesInBox(box, true, bin_size);
        auto bin_assigner = GetParticleBinAtmSim{plo, dxi, domain, bin_size, box};
        DenseBins<ParticleType> bins;
        bins.build(np, pstruct_ptr, ntiles, bin_assigner);
        auto inds    = bins.permutationPtr();
        auto offsets = bins.offsetsPtr();

        auto mask_arr = mask[grid].const_array();

        auto* multiplicity_p   = ptrs.weight_ptr;
        auto* velocity_p0     = ptrs.vel_comp_ptrs[0];
        auto* velocity_p1     = ptrs.vel_comp_ptrs[1];
        auto* velocity_p2     = ptrs.vel_comp_ptrs[2];
        auto* droplet_radius_p = ptrs.radius_field_ptr;
        auto* deep_layer_mass   = ptrs.particle_mass_ptr;
        auto species_mass_p = ptrs.species_mass_ptrs;
        auto aerosol_mass_p = ptrs.aerosol_mass_ptrs;
        auto* species_density_p = ptrs.species_density_arr;
        auto* species_solubility_p = ptrs.species_solubility_arr;
        auto* aerosol_density_p = ptrs.aerosol_density_arr;
        auto* aerosol_solubility_p = ptrs.aerosol_solubility_arr;
        auto water_index     = ctx.water_idx;
        auto rho_zface_store     = ctx.liquid_rho_val;
        auto* level_tag_p = ptrs.live_tag_ptr;

        int num_bins = bins.numBins();

        auto tile_absorbed = amrex::Reduce::Sum<Long>(num_bins,
            [=] AMREX_GPU_DEVICE (int bin_index) -> Long
        {
            auto bin_begin = offsets[bin_index];
            auto bin_offset_hi  = offsets[bin_index+1];
            int bin_particle_count = static_cast<int>(bin_offset_hi - bin_begin);
            if (bin_particle_count < 2) { return 0; }

            unsigned int first_idx = inds[bin_begin];
            IntVect iv = amrex::getParticleCell(pstruct_ptr[first_idx], plo, dxi, domain);
            if (!mask_arr(iv)) { return 0; }

            ParticleReal bin_min_radius = ParticleReal(-1);
            ParticleReal bin_max_radius = ParticleReal(-1);
            for (int k = 0; k < bin_particle_count; k++) {
                unsigned int idx = inds[bin_begin + k];
                if (pstruct_ptr[idx].id() <= 0 || level_tag_p[idx] <= 0) { continue; }
                ParticleReal r = droplet_radius_p[idx];
                if (r > ParticleReal(0)) {
                    if (bin_min_radius < ParticleReal(0) || r < bin_min_radius) { bin_min_radius = r; }
                    if (r > bin_max_radius) { bin_max_radius = r; }
                }
            }
            if (bin_max_radius <= ParticleReal(0)) { return 0; }
            const ParticleReal log_radius_min  = std::log(bin_min_radius);
            const ParticleReal log_radius_span = std::log(bin_max_radius) - log_radius_min;
            const ParticleReal bins_per_log = (log_radius_span > ParticleReal(1.0e-12))
                                       ? (static_cast<ParticleReal>(n_radius_bins) / log_radius_span)
                                       : ParticleReal(0);

            constexpr int MAX_SURVIVORS = 16;
            Long bin_absorbed = 0;

            for (int rb = 0; rb < n_radius_bins; rb++) {
                int cnt = 0;
                for (int k = 0; k < bin_particle_count; k++) {
                    unsigned int idx = inds[bin_begin + k];
                    if (pstruct_ptr[idx].id() <= 0 || level_tag_p[idx] <= 0) { continue; }
                    if (radiusBinIndex(droplet_radius_p[idx], log_radius_min, bins_per_log, n_radius_bins) == rb) { cnt++; }
                }
                if (cnt < 2) { continue; }
                int keep = (cnt + mf/2) / mf;
                if (keep < 1) { keep = 1; }
                if (keep > MAX_SURVIVORS) { keep = MAX_SURVIVORS; }
                if (cnt <= keep) { continue; }

                int kept_slots[MAX_SURVIVORS];
                int ns = 0, cyc = 0;
                for (int k = 0; k < bin_particle_count; k++) {
                    unsigned int idx = inds[bin_begin + k];
                    if (pstruct_ptr[idx].id() <= 0 || level_tag_p[idx] <= 0) { continue; }
                    if (radiusBinIndex(droplet_radius_p[idx], log_radius_min, bins_per_log, n_radius_bins) != rb) { continue; }
                    if (ns < keep) { kept_slots[ns++] = static_cast<int>(idx); continue; }
                    unsigned int h = static_cast<unsigned int>(kept_slots[cyc % keep]); cyc++;

                    ParticleReal removed_mult = multiplicity_p[idx];
                    ParticleReal survivor_mult = multiplicity_p[h];
                    ParticleReal merged_mult = removed_mult + survivor_mult;
                    if (merged_mult <= ParticleReal(0)) { continue; }
                    ParticleReal inv_merged_mult = ParticleReal(1.0) / merged_mult;

                    multiplicity_p[h] = merged_mult;
                    velocity_p0[h] = (removed_mult * velocity_p0[idx] + survivor_mult * velocity_p0[h]) * inv_merged_mult;
                    velocity_p1[h] = (removed_mult * velocity_p1[idx] + survivor_mult * velocity_p1[h]) * inv_merged_mult;
                    velocity_p2[h] = (removed_mult * velocity_p2[idx] + survivor_mult * velocity_p2[h]) * inv_merged_mult;
                    for (int s = 0; s < species_total; s++) {
                        species_mass_p[s][h] = (removed_mult * species_mass_p[s][idx]
                                         + survivor_mult * species_mass_p[s][h]) * inv_merged_mult;
                    }
                    for (int a = 0; a < aerosol_total; a++) {
                        aerosol_mass_p[a][h] = (removed_mult * aerosol_mass_p[a][idx]
                                         + survivor_mult * aerosol_mass_p[a][h]) * inv_merged_mult;
                    }
                    pstruct_ptr[idx].id() = -1;
                    bin_absorbed++;
                }
            }

            for (int k = 0; k < bin_particle_count; k++) {
                unsigned int idx = inds[bin_begin + k];
                if (pstruct_ptr[idx].id() > 0) {
                    refreshDropAttributes(
                        idx, droplet_radius_p, deep_layer_mass,
                        water_index, rho_zface_store, species_total, aerosol_total,
                        species_solubility_p, aerosol_solubility_p,
                        species_mass_p, aerosol_mass_p,
                        species_density_p, aerosol_density_p);
                }
            }

            return bin_absorbed;
        });
        Gpu::synchronize();
        n_absorbed += tile_absorbed;
    });

    ParallelDescriptor::ReduceLongSum(n_absorbed);
    if (n_absorbed > 0) {
        Redistribute(clev, clev);
        Print() << "MergeParticlesAtCoarserLevel: merged " << n_absorbed
                << " excess particles on L" << clev
                << " (de-refined from level " << a_lev << ")\n";
    }
}

void CloudDropPC::AdjustParticlesAtLevelBoundary ()
{
    BL_PROFILE("CloudDropPC::AdjustParticlesAtLevelBoundary()");

    if (!m_split_merge_on_regrid) { return; }
    int finest = finestLevel();

    constexpr int int_slot_offset = DropIntFields::ncomps;
    constexpr int real_slot_offset = DropRealFields::ncomps;
    const int multiplicity_idx   = real_slot_offset + DropRealSoA_RT::droplet_weight;
    const int level_tag_idx = int_slot_offset + DropIntSoA_RT::active;
    const int current_rank = ParallelDescriptor::MyProc();

    for (int flev = 1; flev <= finest; flev++) {
        const int clev = flev - 1;
        const int fine_native_tag = flev + 1;
        const IntVect ref_ratio = m_gdb->refRatio(clev);
        const int children_per_parent = AMREX_D_TERM(ref_ratio[0], *ref_ratio[1], *ref_ratio[2]);
        if (children_per_parent <= 1) { continue; }

        {
            Long n_entrants_total = 0;

            for (ParIterType pti(*this, flev); pti.isValid(); ++pti) {
                auto& ptile = ParticlesAt(flev, pti);
                auto& aos = ptile.GetArrayOfStructs();
                int np = aos.numParticles();
                if (np == 0) { continue; }

                auto& soa = ptile.GetStructOfArrays();
                auto* p_pbox = aos().data();
                auto* level_tag_data = soa.GetIntData(level_tag_idx).data();
                const auto* multiplicity_data = soa.GetRealData(multiplicity_idx).data();
                const ParticleReal split_threshold = static_cast<ParticleReal>(children_per_parent);

                amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
                    if (p_pbox[i].id() > 0
                        && level_tag_data[i] > 0
                        && level_tag_data[i] < fine_native_tag
                        && multiplicity_data[i] < split_threshold) {
                        level_tag_data[i] = fine_native_tag;
                    }
                });

                int n_entrant_tile = amrex::Reduce::Sum<int>(np,
                    [=] AMREX_GPU_DEVICE (int i) -> int {
                        return (p_pbox[i].id() > 0
                                && level_tag_data[i] > 0
                                && level_tag_data[i] < fine_native_tag
                                && multiplicity_data[i] >= split_threshold) ? 1 : 0;
                    });
                if (n_entrant_tile == 0) { continue; }

                Gpu::DeviceVector<int> entrant_mask_d(np);
                auto* entrant_mask = entrant_mask_d.data();
                amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
                    entrant_mask[i] = (p_pbox[i].id() > 0
                                   && level_tag_data[i] > 0
                                   && level_tag_data[i] < fine_native_tag
                                   && multiplicity_data[i] >= split_threshold) ? 1 : 0;
                });

                ParticleTileType src_tile;
                src_tile.define(NumRuntimeRealComps(), NumRuntimeIntComps());
                src_tile.resize(n_entrant_tile);
                amrex::filterParticles(src_tile, ptile, entrant_mask, 0, 0, np);

                int n_clones = n_entrant_tile * (children_per_parent - 1);
                ParticleTileType clone_tile;
                clone_tile.define(NumRuntimeRealComps(), NumRuntimeIntComps());
                clone_tile.resize(n_clones);
                for (int c = 0; c < children_per_parent - 1; c++) {
                    amrex::copyParticles(clone_tile, src_tile, 0, c * n_entrant_tile, n_entrant_tile);
                }

                Long pid = ParticleType::NextID();
                ParticleType::NextID(pid + static_cast<Long>(n_clones));
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    static_cast<Long>(pid + n_clones) < LastParticleID,
                    "particle id overflow in AdjustParticlesAtLevelBoundary split");

                auto& clone_records = clone_tile.GetArrayOfStructs();
                auto* clone_rec_p = clone_records().data();
                const Long first_new_id = pid;
                const int proc = current_rank;
                amrex::ParallelFor(n_clones, [=] AMREX_GPU_DEVICE (int i) {
                    clone_rec_p[i].id()  = static_cast<int>(first_new_id + i);
                    clone_rec_p[i].cpu() = proc;
                });

                auto& clone_fields = clone_tile.GetStructOfArrays();
                auto* clone_multiplicity = clone_fields.GetRealData(multiplicity_idx).data();

                const int nst = n_entrant_tile;
                const int kf  = children_per_parent;
                amrex::ParallelFor(n_clones, [=] AMREX_GPU_DEVICE (int i) {
                    long xil  = static_cast<long>(clone_multiplicity[i] + ParticleReal(0.5));
                    long base = xil / kf;
                    long rem  = xil - base * kf;
                    int  p    = (i / nst) + 1;
                    clone_multiplicity[i] = static_cast<ParticleReal>(base + (p < rem ? 1 : 0));
                });

                auto* orig_multiplicity   = soa.GetRealData(multiplicity_idx).data();
                auto* orig_level_tag_p = soa.GetIntData(level_tag_idx).data();
                amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
                    if (entrant_mask[i]) {
                        long xil  = static_cast<long>(orig_multiplicity[i] + ParticleReal(0.5));
                        long base = xil / kf;
                        long rem  = xil - base * kf;
                        orig_multiplicity[i]   = static_cast<ParticleReal>(base + (rem > 0 ? 1 : 0));
                        orig_level_tag_p[i]  = fine_native_tag;
                    }
                });
                Gpu::synchronize();

                auto old_np = ptile.numParticles();
                ptile.resize(old_np + n_clones);
                amrex::copyParticles(ptile, clone_tile, 0, old_np, n_clones);

                auto* added_level_tag_p = ptile.GetStructOfArrays()
                    .GetIntData(level_tag_idx).data();
                amrex::ParallelFor(n_clones, [=] AMREX_GPU_DEVICE (int i) {
                    added_level_tag_p[old_np + i] = fine_native_tag;
                });

                n_entrants_total += n_entrant_tile;
            }

            ParallelDescriptor::ReduceLongSum(n_entrants_total);
            if (n_entrants_total > 0) {
                Redistribute(flev, flev);
                Print() << "AdjustParticlesAtLevelBoundary: split " << n_entrants_total
                        << " new entrants on L" << flev << "\n";
            }
        }

        {
            const auto& geom_f = m_gdb->Geom(flev);
            const auto fine_prob_lo = geom_f.ProbLoArray();
            const auto fine_inv_dx = geom_f.InvCellSizeArray();
            const auto fine_spacing  = geom_f.CellSizeArray();
            const auto domain_f = geom_f.Domain();
            Long n_spawned = 0;

            for (ParIterType pti(*this, flev); pti.isValid(); ++pti) {
                auto& ptile = ParticlesAt(flev, pti);
                auto& aos = ptile.GetArrayOfStructs();
                auto& soa = ptile.GetStructOfArrays();
                int np = aos.numParticles();
                if (np == 0) { continue; }

                Box box = ParticleBoxArray(flev)[pti.index()];
                auto* pstruct = aos().data();

                const IntVect bin_extent{AMREX_D_DECL(1,1,1)};
                auto bin_assigner = GetParticleBinAtmSim{fine_prob_lo, fine_inv_dx, domain_f, bin_extent, box};
                DenseBins<ParticleType> bins;
                bins.build(np, pstruct, numTilesInBox(box, true, bin_extent), bin_assigner);
                int num_bins = bins.numBins();
                auto* device_offsets = bins.offsetsPtr();
                auto* device_perm    = bins.permutationPtr();

                Gpu::DeviceVector<int> level_tag_count_d(num_bins, 0);
                Gpu::DeviceVector<int> first_tagged_idx_d(num_bins, -1);
                auto* active_count = level_tag_count_d.data();
                auto* first_tagged_idx = first_tagged_idx_d.data();
                const auto* tile_level_tag_p = soa.GetIntData(level_tag_idx).data();

                amrex::ParallelFor(num_bins, [=] AMREX_GPU_DEVICE (int b) {
                    auto bstart = device_offsets[b];
                    auto bin_top  = device_offsets[b+1];
                    int count = 0;
                    int first = -1;
                    for (auto k = bstart; k < bin_top; k++) {
                        unsigned int idx = device_perm[k];
                        if (pstruct[idx].id() > 0 && tile_level_tag_p[idx] > 0) {
                            count++;
                            if (first < 0 || static_cast<int>(idx) < first) {
                                first = static_cast<int>(idx);
                            }
                        }
                    }
                    active_count[b] = count;
                    first_tagged_idx[b] = first;
                });

                Gpu::DeviceVector<int> donor_particle_idx_d(num_bins, -1);
                auto* donor_particle_idx = donor_particle_idx_d.data();
                const auto blen = box.length();
                const auto blo  = box.smallEnd();
                const auto rr   = ref_ratio;

                amrex::ParallelFor(num_bins, [=] AMREX_GPU_DEVICE (int b) {
                    if (active_count[b] > 0) { return; }
                    int bx = b % blen[0];
                    int by = (b / blen[0]) % blen[1];
                    int bz = b / (blen[0] * blen[1]);

                    const int gi = blo[0] + bx;
                    const int gj = blo[1] + by;
                    const int gk = blo[2] + bz;
                    const int pi = amrex::coarsen(gi, rr[0]);
                    const int pj = amrex::coarsen(gj, rr[1]);
                    const int pk = amrex::coarsen(gk, rr[2]);

                    const int neighbor_offsets[6][3] = {
                        {-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}
                    };
                    for (int n = 0; n < 6; n++) {
                        int nx = bx + neighbor_offsets[n][0];
                        int ny = by + neighbor_offsets[n][1];
                        int nz = bz + neighbor_offsets[n][2];
                        if (nx < 0 || nx >= blen[0] || ny < 0 || ny >= blen[1] ||
                            nz < 0 || nz >= blen[2]) { continue; }
                        const int ngi = blo[0] + nx;
                        const int ngj = blo[1] + ny;
                        const int ngk = blo[2] + nz;
                        if (amrex::coarsen(ngi, rr[0]) != pi || amrex::coarsen(ngj, rr[1]) != pj ||
                            amrex::coarsen(ngk, rr[2]) != pk) { continue; }
                        int nb = nx + blen[0] * (ny + blen[1] * nz);
                        if (active_count[nb] >= 2 && first_tagged_idx[nb] >= 0) {
                            donor_particle_idx[b] = first_tagged_idx[nb];
                            return;
                        }
                    }
                    for (int n = 0; n < 6; n++) {
                        int nx = bx + neighbor_offsets[n][0];
                        int ny = by + neighbor_offsets[n][1];
                        int nz = bz + neighbor_offsets[n][2];
                        if (nx < 0 || nx >= blen[0] || ny < 0 || ny >= blen[1] ||
                            nz < 0 || nz >= blen[2]) { continue; }
                        const int ngi = blo[0] + nx;
                        const int ngj = blo[1] + ny;
                        const int ngk = blo[2] + nz;
                        if (amrex::coarsen(ngi, rr[0]) != pi || amrex::coarsen(ngj, rr[1]) != pj ||
                            amrex::coarsen(ngk, rr[2]) != pk) { continue; }
                        int nb = nx + blen[0] * (ny + blen[1] * nz);
                        if (first_tagged_idx[nb] >= 0) {
                            donor_particle_idx[b] = first_tagged_idx[nb];
                            return;
                        }
                    }
                });

                int n_injection_bins = amrex::Reduce::Sum<int>(num_bins,
                    [=] AMREX_GPU_DEVICE (int b) -> int {
                        return (donor_particle_idx[b] >= 0) ? 1 : 0;
                    });
                if (n_injection_bins == 0) { continue; }

                Gpu::DeviceVector<int> inject_mask_d(num_bins);
                auto* inject_mask = inject_mask_d.data();
                amrex::ParallelFor(num_bins, [=] AMREX_GPU_DEVICE (int b) {
                    inject_mask[b] = (donor_particle_idx[b] >= 0) ? 1 : 0;
                });

                Gpu::DeviceVector<int> inject_prefix_d(num_bins);
                auto* inject_prefix = inject_prefix_d.data();
                Gpu::exclusive_scan(inject_mask, inject_mask + num_bins, inject_prefix);

                Gpu::DeviceVector<int> packed_donor_d(n_injection_bins);
                Gpu::DeviceVector<int> packed_bin_d(n_injection_bins);
                auto* packed_donor = packed_donor_d.data();
                auto* packed_bin   = packed_bin_d.data();
                amrex::ParallelFor(num_bins, [=] AMREX_GPU_DEVICE (int b) {
                    if (donor_particle_idx[b] >= 0) {
                        int pos = inject_prefix[b];
                        packed_donor[pos] = donor_particle_idx[b];
                        packed_bin[pos]   = b;
                    }
                });

                ParticleTileType injection_tile;
                injection_tile.define(NumRuntimeRealComps(), NumRuntimeIntComps());
                injection_tile.resize(n_injection_bins);

                auto& inject_records = injection_tile.GetArrayOfStructs();
                auto* inject_rec_p = inject_records().data();
                amrex::ParallelFor(n_injection_bins, [=] AMREX_GPU_DEVICE (int i) {
                    inject_rec_p[i] = pstruct[packed_donor[i]];
                });

                auto& inject_fields = injection_tile.GetStructOfArrays();
                for (int c = 0; c < soa.NumRealComps(); c++) {
                    auto* src = soa.GetRealData(c).data();
                    auto* dst = inject_fields.GetRealData(c).data();
                    amrex::ParallelFor(n_injection_bins, [=] AMREX_GPU_DEVICE (int i) {
                        dst[i] = src[packed_donor[i]];
                    });
                }
                for (int c = 0; c < soa.NumIntComps(); c++) {
                    auto* src = soa.GetIntData(c).data();
                    auto* dst = inject_fields.GetIntData(c).data();
                    amrex::ParallelFor(n_injection_bins, [=] AMREX_GPU_DEVICE (int i) {
                        dst[i] = src[packed_donor[i]];
                    });
                }

                Long pid = ParticleType::NextID();
                ParticleType::NextID(pid + static_cast<Long>(n_injection_bins));
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    static_cast<Long>(pid + n_injection_bins) < LastParticleID,
                    "particle id overflow during empty-cell repopulation");

                const Long first_new_id = pid;
                const int proc = current_rank;
                const auto local_prob_lo  = fine_prob_lo;
                const auto local_cell_size   = fine_spacing;
                const auto local_box_len = blen;
                const auto local_box_lo  = box.smallEnd();
                auto* inject_level_tag_p = inject_fields.GetIntData(level_tag_idx).data();
                auto* box_inject_weight = inject_fields.GetRealData(multiplicity_idx).data();

                Gpu::DeviceVector<int> donor_uses_d(np, 0);
                Gpu::DeviceVector<int> donor_piece_rank_d(n_injection_bins);
                auto* donor_uses = donor_uses_d.data();
                auto* donor_piece_rank = donor_piece_rank_d.data();
                amrex::ParallelFor(n_injection_bins, [=] AMREX_GPU_DEVICE (int i) {
                    const int upwind_value = packed_donor[i];
                    Gpu::Atomic::AddNoRet(&donor_uses[upwind_value], 1);
                    const IntVect cell = getParticleCell(pstruct[upwind_value], fine_prob_lo, fine_inv_dx, domain_f);
                    int piece = 1;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        for (int side = -1; side <= 1; side += 2) {
                            IntVect neighbor = cell;
                            neighbor[d] += side;
                            if (!box.contains(neighbor)) { continue; }
                            const IntVect local = neighbor - local_box_lo;
                            const int b = local[0] + local_box_len[0] *
                                          (local[1] + local_box_len[1] * local[2]);
                            if (b < packed_bin[i] && donor_particle_idx[b] == upwind_value) { ++piece; }
                        }
                    }
                    donor_piece_rank[i] = piece;
                });

                amrex::ParallelFor(n_injection_bins, [=] AMREX_GPU_DEVICE (int i) {
                    inject_rec_p[i].id()  = static_cast<int>(first_new_id + i);
                    inject_rec_p[i].cpu() = proc;

                    int b = packed_bin[i];
                    int cell_ix = (b % local_box_len[0]) + local_box_lo[0];
                    int cell_iy = ((b / local_box_len[0]) % local_box_len[1]) + local_box_lo[1];
                    int vertical_cell_index = (b / (local_box_len[0] * local_box_len[1])) + local_box_lo[2];

                    inject_rec_p[i].pos(0) = local_prob_lo[0] + (cell_ix + Real(0.5)) * local_cell_size[0];
                    inject_rec_p[i].pos(1) = local_prob_lo[1] + (cell_iy + Real(0.5)) * local_cell_size[1];
                    inject_rec_p[i].pos(2) = local_prob_lo[2] + (vertical_cell_index + Real(0.5)) * local_cell_size[2];

                    inject_level_tag_p[i] = fine_native_tag;
                    const ParticleReal xi = box_inject_weight[i];
                    const int requested = donor_uses[packed_donor[i]] + 1;
                    const int pieces = xi >= ParticleReal(requested) ? requested
                        : amrex::max(1, static_cast<int>(xi));
                    if (donor_piece_rank[i] < pieces) {
                        box_inject_weight[i] = amrex::Math::floor(xi / ParticleReal(pieces));
                    } else {
                        inject_rec_p[i].id() = -1;
                        inject_level_tag_p[i] = 0;
                        box_inject_weight[i] = ParticleReal(0);
                    }
                });
                auto* orig_multiplicity = soa.GetRealData(multiplicity_idx).data();
                amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
                    if (donor_uses[i] == 0) { return; }
                    const ParticleReal xi = orig_multiplicity[i];
                    const int requested = donor_uses[i] + 1;
                    const int pieces = xi >= ParticleReal(requested) ? requested
                        : amrex::max(1, static_cast<int>(xi));
                    const ParticleReal base = amrex::Math::floor(xi / ParticleReal(pieces));
                    orig_multiplicity[i] = xi - ParticleReal(pieces-1) * base;
                });
                Gpu::streamSynchronize();
                const int old_np = static_cast<int>(ptile.numParticles());
                ptile.resize(old_np + n_injection_bins);
                const int n_appended = amrex::filterParticles(
                    ptile, injection_tile, KeepValidFilter(), 0, old_np, n_injection_bins);
                ptile.resize(old_np + n_appended);

                n_spawned += n_appended;
            }

            ParallelDescriptor::ReduceLongSum(n_spawned);
            if (n_spawned > 0) {
                Redistribute(flev, flev);
                Print() << "AdjustParticlesAtLevelBoundary: repopulated " << n_spawned
                        << " empty cells on L" << flev << "\n";
            }
        }
    }

    for (int lev = 0; lev <= finest; lev++) {
        const int self_tag_id = lev + 1;
        const auto& geom = m_gdb->Geom(lev);
        const auto plo = geom.ProbLoArray();
        const auto dxi = geom.InvCellSizeArray();
        const auto domain = geom.Domain();

        const int species_total = m_num_kinds;
        const int aerosol_total = m_num_aerosol_kinds;
        const int n_radius_bins = (m_num_cloud_drops_per_cell >= 2) ? amrex::min(m_num_cloud_drops_per_cell, 256) : 60;
        const auto ctx = assembleProcessContext(lev);
        const IntVect bin_size = {AMREX_D_DECL(1,1,1)};
        Long n_absorbed = 0;

        visitParticleTilesSerial(lev, ctx,
            [&](ParIterType&  , int grid, ParticleType* pstruct_ptr,
                const DropletProcess::ParticleFieldPtrs& ptrs,
                const DropletProcess::ProcessSetup&  )
        {
            const size_t np = static_cast<size_t>(ptrs.num_particles);
            if (np == 0) { return; }

            int n_above_native = amrex::Reduce::Sum<int>(static_cast<int>(np),
                [=] AMREX_GPU_DEVICE (int i) -> int {
                    return (pstruct_ptr[i].id() > 0
                            && ptrs.live_tag_ptr[i] > self_tag_id) ? 1 : 0;
                });
            if (n_above_native == 0) { return; }

            Box box = ParticleBoxArray(lev)[grid];
            int ntiles = numTilesInBox(box, true, bin_size);
            auto bin_assigner = GetParticleBinAtmSim{plo, dxi, domain, bin_size, box};
            DenseBins<ParticleType> bins;
            bins.build(np, pstruct_ptr, ntiles, bin_assigner);
            auto inds    = bins.permutationPtr();
            auto offsets = bins.offsetsPtr();

            auto* multiplicity_p   = ptrs.weight_ptr;
            auto* velocity_p0     = ptrs.vel_comp_ptrs[0];
            auto* velocity_p1     = ptrs.vel_comp_ptrs[1];
            auto* velocity_p2     = ptrs.vel_comp_ptrs[2];
            auto* droplet_radius_p = ptrs.radius_field_ptr;
            auto* deep_layer_mass   = ptrs.particle_mass_ptr;
            auto species_mass_p = ptrs.species_mass_ptrs;
            auto aerosol_mass_p = ptrs.aerosol_mass_ptrs;
            auto* species_density_p = ptrs.species_density_arr;
            auto* species_solubility_p = ptrs.species_solubility_arr;
            auto* aerosol_density_p = ptrs.aerosol_density_arr;
            auto* aerosol_solubility_p = ptrs.aerosol_solubility_arr;
            auto water_index     = ctx.water_idx;
            auto rho_zface_store     = ctx.liquid_rho_val;
            auto* level_tag_int_p = ptrs.live_tag_ptr;
            const int own_native_tag = self_tag_id;

            int num_bins = bins.numBins();

            auto tile_absorbed = amrex::Reduce::Sum<Long>(num_bins,
                [=] AMREX_GPU_DEVICE (int bin_index) -> Long
            {
                auto bin_begin = offsets[bin_index];
                auto bin_offset_hi  = offsets[bin_index+1];
                int bin_particle_count = static_cast<int>(bin_offset_hi - bin_begin);
                if (bin_particle_count < 2) {
                    if (bin_particle_count == 1) {
                        unsigned int idx = inds[bin_begin];
                        if (pstruct_ptr[idx].id() > 0 && level_tag_int_p[idx] > own_native_tag) {
                            level_tag_int_p[idx] = own_native_tag;
                        }
                    }
                    return 0;
                }

                ParticleReal bin_min_radius = ParticleReal(-1);
                ParticleReal bin_max_radius = ParticleReal(-1);
                for (int k = 0; k < bin_particle_count; k++) {
                    unsigned int idx = inds[bin_begin + k];
                    if (pstruct_ptr[idx].id() <= 0 || level_tag_int_p[idx] <= 0) { continue; }
                    ParticleReal r = droplet_radius_p[idx];
                    if (r > ParticleReal(0)) {
                        if (bin_min_radius < ParticleReal(0) || r < bin_min_radius) { bin_min_radius = r; }
                        if (r > bin_max_radius) { bin_max_radius = r; }
                    }
                }
                if (bin_max_radius <= ParticleReal(0)) { return 0; }
                const ParticleReal log_radius_min  = std::log(bin_min_radius);
                const ParticleReal log_radius_span = std::log(bin_max_radius) - log_radius_min;
                const ParticleReal bins_per_log = (log_radius_span > ParticleReal(1.0e-12))
                                           ? (static_cast<ParticleReal>(n_radius_bins) / log_radius_span)
                                           : ParticleReal(0);

                Long bin_absorbed = 0;

                for (int rb = 0; rb < n_radius_bins; rb++) {
                    int host = -1;
                    for (int k = 0; k < bin_particle_count; k++) {
                        unsigned int idx = inds[bin_begin + k];
                        if (pstruct_ptr[idx].id() <= 0 || level_tag_int_p[idx] != own_native_tag) { continue; }
                        if (radiusBinIndex(droplet_radius_p[idx], log_radius_min, bins_per_log, n_radius_bins) == rb) {
                            host = static_cast<int>(idx); break;
                        }
                    }
                    if (host < 0) {
                        for (int k = 0; k < bin_particle_count; k++) {
                            unsigned int idx = inds[bin_begin + k];
                            if (pstruct_ptr[idx].id() <= 0 || level_tag_int_p[idx] <= own_native_tag) { continue; }
                            if (radiusBinIndex(droplet_radius_p[idx], log_radius_min, bins_per_log, n_radius_bins) == rb) {
                                level_tag_int_p[idx] = own_native_tag;
                                host = static_cast<int>(idx); break;
                            }
                        }
                    }
                    if (host < 0) { continue; }

                    unsigned int h = static_cast<unsigned int>(host);
                    for (int k = 0; k < bin_particle_count; k++) {
                        unsigned int idx = inds[bin_begin + k];
                        if (static_cast<int>(idx) == host) { continue; }
                        if (pstruct_ptr[idx].id() <= 0 || level_tag_int_p[idx] <= own_native_tag) { continue; }
                        if (radiusBinIndex(droplet_radius_p[idx], log_radius_min, bins_per_log, n_radius_bins) != rb) { continue; }

                        ParticleReal removed_mult = multiplicity_p[idx];
                        ParticleReal survivor_mult = multiplicity_p[h];
                        ParticleReal merged_mult = removed_mult + survivor_mult;
                        if (merged_mult <= ParticleReal(0)) { continue; }
                        ParticleReal inv_merged_mult = ParticleReal(1.0) / merged_mult;

                        multiplicity_p[h] = merged_mult;
                        velocity_p0[h] = (removed_mult * velocity_p0[idx] + survivor_mult * velocity_p0[h]) * inv_merged_mult;
                        velocity_p1[h] = (removed_mult * velocity_p1[idx] + survivor_mult * velocity_p1[h]) * inv_merged_mult;
                        velocity_p2[h] = (removed_mult * velocity_p2[idx] + survivor_mult * velocity_p2[h]) * inv_merged_mult;
                        for (int s = 0; s < species_total; s++) {
                            species_mass_p[s][h] = (removed_mult * species_mass_p[s][idx]
                                             + survivor_mult * species_mass_p[s][h]) * inv_merged_mult;
                        }
                        for (int a = 0; a < aerosol_total; a++) {
                            aerosol_mass_p[a][h] = (removed_mult * aerosol_mass_p[a][idx]
                                             + survivor_mult * aerosol_mass_p[a][h]) * inv_merged_mult;
                        }
                        pstruct_ptr[idx].id() = -1;
                        bin_absorbed++;
                    }
                }

                for (int k = 0; k < bin_particle_count; k++) {
                    unsigned int idx = inds[bin_begin + k];
                    if (pstruct_ptr[idx].id() > 0 && level_tag_int_p[idx] == own_native_tag) {
                        refreshDropAttributes(
                            idx, droplet_radius_p, deep_layer_mass,
                            water_index, rho_zface_store, species_total, aerosol_total,
                            species_solubility_p, aerosol_solubility_p,
                            species_mass_p, aerosol_mass_p,
                            species_density_p, aerosol_density_p);
                    }
                }
                return bin_absorbed;
            });
            Gpu::synchronize();
            n_absorbed += tile_absorbed;
        });

        ParallelDescriptor::ReduceLongSum(n_absorbed);
        if (n_absorbed > 0) {
            Redistribute(lev, lev);
            Print() << "AdjustParticlesAtLevelBoundary: merged " << n_absorbed
                    << " excess-tag particles on L" << lev << "\n";
        }
    }
}

