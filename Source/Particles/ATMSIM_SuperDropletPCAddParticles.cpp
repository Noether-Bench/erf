#include <random>
#include "ATMSIM_CloudDropPC.H"
#include "ATMSIM_TerrainCoordMap.H"
#include <AMReX_MultiFabUtil.H>


using namespace amrex;
using namespace CloudDropPCDefn;

void CloudDropPC::setDropletCountInBox (int a_lev,
                                              iMultiFab& a_droplet_counts,
                                              const int a_count_per_cell,
                                              const UniqueFabPtr& a_node_heights_ptr,
                                              const RealBox& a_box,
                                              const bool a_partial_cell)
{
    BL_PROFILE("CloudDropPC::setDropletCountInBox()");
    a_droplet_counts.setVal(0);

    const auto dx = Geom(a_lev).CellSizeArray();
    const auto plo = Geom(a_lev).ProbLoArray();

    const Real region_lo0 = a_box.lo(0), region_lo1 = a_box.lo(1), region_lo2 = a_box.lo(2);
    const Real region_hi0 = a_box.hi(0), region_hi1 = a_box.hi(1), region_hi2 = a_box.hi(2);

    for(MFIter mfi = MakeMFIter(a_lev); mfi.isValid(); ++mfi) {
        const Box& tile_box  = mfi.tilebox();
        auto droplet_counts_arr = a_droplet_counts[mfi].array();
        if (a_node_heights_ptr) {
            const auto height_arr = (*a_node_heights_ptr)[mfi].array();
            ParallelFor(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                bool flag = false;
                if (a_partial_cell) {
                    RealBox subgrid_bounds( plo[0]+i*dx[0],
                                      plo[1]+j*dx[1],
                                      height_arr(i,j,k),
                                      plo[0]+(i+1)*dx[0],
                                      plo[1]+(j+1)*dx[1],
                                      height_arr(i+1,j+1,k+1) );
                    if (subgrid_bounds.contains(a_box)) { flag = true; }
                } else {
                    Real x = plo[0] + (i + half_value)*dx[0];
                    Real y = plo[1] + (j + half_value)*dx[1];
                    Real z = Real(0.125) * (height_arr(i,j  ,k  ) + height_arr(i+1,j  ,k  ) +
                                      height_arr(i,j+1,k  ) + height_arr(i+1,j+1,k  ) +
                                      height_arr(i,j  ,k+1) + height_arr(i+1,j  ,k+1) +
                                      height_arr(i,j+1,k+1) + height_arr(i+1,j+1,k+1) );
                    bool in_box = AMREX_D_TERM(   (x >= region_lo0) && (x < region_hi0),
                                               && (y >= region_lo1) && (y < region_hi1),
                                               && (z >= region_lo2) && (z < region_hi2) );
                    if (in_box) { flag = true; }
                }
                if (flag) { droplet_counts_arr(i,j,k) = a_count_per_cell; }
            });
        } else {
            ParallelFor(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                bool flag = false;
                if (a_partial_cell) {
                    RealBox subgrid_bounds( plo[0]+i*dx[0],
                                      plo[1]+j*dx[1],
                                      plo[2]+k*dx[2],
                                      plo[0]+(i+1)*dx[0],
                                      plo[1]+(j+1)*dx[1],
                                      plo[2]+(k+1)*dx[2] );
                    if (subgrid_bounds.contains(a_box)) { flag = true; }
                } else {
                    Real x = plo[0] + (i + half_value)*dx[0];
                    Real y = plo[1] + (j + half_value)*dx[1];
                    Real z = plo[2] + (k + half_value)*dx[2];
                    bool in_box = AMREX_D_TERM(   (x >= region_lo0) && (x < region_hi0),
                                               && (y >= region_lo1) && (y < region_hi1),
                                               && (z >= region_lo2) && (z < region_hi2) );
                    if (in_box) { flag = true; }
                }
                if (flag) { droplet_counts_arr(i,j,k) = a_count_per_cell; }
            });
        }
    }

    return;
}

void CloudDropPC::setDropletCountPerBox (int a_lev,
                                     iMultiFab& a_droplet_counts,
                                     const int a_count_total,
                                     const RealBox& a_box,
                                     const unsigned int a_rng_seed,
                                     const UniqueFabPtr& a_node_heights_ptr)
{
    BL_PROFILE("CloudDropPC::setDropletCountPerBox()");
    a_droplet_counts.setVal(0);
    if (a_count_total <= 0) { return; }

    const auto dxi = Geom(a_lev).InvCellSizeArray();
    const auto plo = Geom(a_lev).ProbLoArray();

    if (m_nonuniform_dz) {
        Gpu::DeviceVector<GpuArray<Real,AMREX_SPACEDIM>> position_d(a_count_total);
        {
            Vector<GpuArray<Real,AMREX_SPACEDIM>> position_h(a_count_total);
            std::mt19937 gen(a_rng_seed);
            std::uniform_real_distribution<Real> u(Real(0.0), Real(1.0));
            for (int n = 0; n < a_count_total; ++n) {
                const Real x = a_box.lo(0) + u(gen)*(a_box.hi(0) - a_box.lo(0));
                const Real y = a_box.lo(1) + u(gen)*(a_box.hi(1) - a_box.lo(1));
                const Real z = a_box.lo(2) + u(gen)*(a_box.hi(2) - a_box.lo(2));
                position_h[n] = {AMREX_D_DECL(x, y, z)};
            }
            Gpu::copy(Gpu::hostToDevice, position_h.begin(), position_h.end(), position_d.begin());
        }
        const auto* position_ptr = position_d.data();
        const int count_total = a_count_total;
        const Box& dom = Geom(a_lev).Domain();
        const int k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);

        for (MFIter mfi = MakeMFIter(a_lev); mfi.isValid(); ++mfi) {
            const Box& tile_box = mfi.tilebox();
            auto droplet_counts_arr = a_droplet_counts[mfi].array();
            const auto z_node_heights = (*a_node_heights_ptr)[mfi].const_array();
            ParallelFor(count_total, [=] AMREX_GPU_DEVICE (int n) noexcept
            {
                const auto& x = position_ptr[n];
                const int i = static_cast<int>(amrex::Math::floor((x[0]-plo[0])*dxi[0]));
                const int j = static_cast<int>(amrex::Math::floor((x[1]-plo[1])*dxi[1]));
                if (i < tile_box.smallEnd(0) || i > tile_box.bigEnd(0)) { return; }
                if (j < tile_box.smallEnd(1) || j > tile_box.bigEnd(1)) { return; }
                const Real zeta = ATMSIM::ParticleCoordMap::coord_from_height(x[0], x[1], x[2], plo, dxi, z_node_heights, k_max);
                const int k = static_cast<int>(amrex::Math::floor((zeta-plo[2])*dxi[2]));
                if (tile_box.contains(IntVect(AMREX_D_DECL(i,j,k)))) {
                    Gpu::Atomic::AddNoRet(&droplet_counts_arr(i,j,k), 1);
                }
            });
        }
        return;
    }

    Gpu::DeviceVector<IntVect> cell_index_d(a_count_total);
    {
        Vector<IntVect> cell_index_h(a_count_total);
        std::mt19937 gen(a_rng_seed);
        std::uniform_real_distribution<Real> u(Real(0.0), Real(1.0));
        for (int n = 0; n < a_count_total; ++n) {
            const Real x = a_box.lo(0) + u(gen)*(a_box.hi(0) - a_box.lo(0));
            const Real y = a_box.lo(1) + u(gen)*(a_box.hi(1) - a_box.lo(1));
            const Real z = a_box.lo(2) + u(gen)*(a_box.hi(2) - a_box.lo(2));
            cell_index_h[n] = IntVect(AMREX_D_DECL(
                static_cast<int>(std::floor((x-plo[0])*dxi[0])),
                static_cast<int>(std::floor((y-plo[1])*dxi[1])),
                static_cast<int>(std::floor((z-plo[2])*dxi[2])) ));
        }
        Gpu::copy(Gpu::hostToDevice, cell_index_h.begin(), cell_index_h.end(), cell_index_d.begin());
    }
    const IntVect* cells_ptr = cell_index_d.data();
    const int count_total = a_count_total;

    for (MFIter mfi = MakeMFIter(a_lev); mfi.isValid(); ++mfi) {
        const Box& tile_box = mfi.tilebox();
        auto droplet_counts_arr = a_droplet_counts[mfi].array();
        ParallelFor(count_total, [=] AMREX_GPU_DEVICE (int n) noexcept
        {
            const IntVect iv = cells_ptr[n];
            if (tile_box.contains(iv)) {
                Gpu::Atomic::AddNoRet(&droplet_counts_arr(iv[0],iv[1],iv[2]), 1);
            }
        });
    }

    return;
}

void CloudDropPC::setDropletCountInZone ( int a_lev,
                                                  iMultiFab& a_droplet_counts,
                                                  const int a_count_per_cell,
                                                  const UniqueFabPtr& a_node_heights_ptr,
                                                  const RealBox& a_zone_box,
                                                  const bool a_partial_cell  )
{
    BL_PROFILE("CloudDropPC::setDropletCountInZone()");
    a_droplet_counts.setVal(0);

    const auto dx = Geom(a_lev).CellSizeArray();
    const auto plo = Geom(a_lev).ProbLoArray();

    for(MFIter mfi = MakeMFIter(a_lev); mfi.isValid(); ++mfi) {
        const Box& tile_box  = mfi.tilebox();
        auto droplet_counts_arr = a_droplet_counts[mfi].array();
        if (a_node_heights_ptr) {
            const auto height_arr = (*a_node_heights_ptr)[mfi].array();
            ParallelFor(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                bool flag = false;
                if (a_partial_cell) {
                    RealBox subgrid_bounds( plo[0]+i*dx[0],
                                      plo[1]+j*dx[1],
                                      height_arr(i,j,k),
                                      plo[0]+(i+1)*dx[0],
                                      plo[1]+(j+1)*dx[1],
                                      height_arr(i+1,j+1,k+1) );
                    if (subgrid_bounds.contains(a_zone_box.lo())) { flag = true; }
                } else {
                    Real x = plo[0] + (i + half_value)*dx[0];
                    Real y = plo[1] + (j + half_value)*dx[1];
                    Real z = Real(0.125) * (height_arr(i,j  ,k  ) + height_arr(i+1,j  ,k  ) +
                                      height_arr(i,j+1,k  ) + height_arr(i+1,j+1,k  ) +
                                      height_arr(i,j  ,k+1) + height_arr(i+1,j  ,k+1) +
                                      height_arr(i,j+1,k+1) + height_arr(i+1,j+1,k+1) );

                    const auto& x_c = a_zone_box.lo();
                    const auto& x_r = a_zone_box.hi();

                    Real rad = zero;
                    if (x_r[0] > 0) rad += amrex::Math::powi<2>((x - x_c[0])/x_r[0]);
                    if (x_r[1] > 0) rad += amrex::Math::powi<2>((y - x_c[1])/x_r[1]);
                    if (x_r[2] > 0) rad += amrex::Math::powi<2>((z - x_c[2])/x_r[2]);
                    rad = std::sqrt(rad);

                    if(rad <= one) { flag = true; }
                }
                if (flag) { droplet_counts_arr(i,j,k) = a_count_per_cell; }
            });
        } else {
            ParallelFor(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                bool flag = false;
                if (a_partial_cell) {
                    RealBox subgrid_bounds( plo[0]+i*dx[0],
                                      plo[1]+j*dx[1],
                                      plo[2]+k*dx[2],
                                      plo[0]+(i+1)*dx[0],
                                      plo[1]+(j+1)*dx[1],
                                      plo[2]+(k+1)*dx[2] );
                    if (subgrid_bounds.contains(a_zone_box.lo())) { flag = true; }
                } else {
                    Real x = plo[0] + (i + half_value)*dx[0];
                    Real y = plo[1] + (j + half_value)*dx[1];
                    Real z = plo[2] + (k + half_value)*dx[2];

                    const auto& x_c = a_zone_box.lo();
                    const auto& x_r = a_zone_box.hi();

                    Real rad = zero;
                    if (x_r[0] > 0) rad += amrex::Math::powi<2>((x - x_c[0])/x_r[0]);
                    if (x_r[1] > 0) rad += amrex::Math::powi<2>((y - x_c[1])/x_r[1]);
                    if (x_r[2] > 0) rad += amrex::Math::powi<2>((z - x_c[2])/x_r[2]);
                    rad = std::sqrt(rad);

                    if(rad <= one) { flag = true; }
                }
                if (flag) { droplet_counts_arr(i,j,k) = a_count_per_cell; }
            });
        }
    }

    return;
}

void CloudDropPC::addParticles ( int a_lev,
                                    const UniqueFabPtr& a_node_heights_ptr,
                                    const DropInitProperties& a_init,
                                    bool fill_on_composite )
{
    BL_PROFILE("CloudDropPC::addParticles");

    const auto cell_size_h = Geom(a_lev).CellSize();
    const Real cell_volume = cell_size_h[0]*cell_size_h[1]*cell_size_h[2];
    const auto dx = Geom(a_lev).CellSizeArray();
    const auto dxi = Geom(a_lev).InvCellSizeArray();
    const auto plo = Geom(a_lev).ProbLoArray();
    const auto region_volume = a_init.volume();
    const bool partial_cell = (region_volume < cell_volume);
    const auto itype = a_init.m_type;
    const Box& dom = Geom(a_lev).Domain();
    const int k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);
    const bool dz_varies = m_nonuniform_dz;
    AMREX_ALWAYS_ASSERT(!dz_varies || a_node_heights_ptr);

    const bool is_per_box = a_init.isPerBox();
    const bool counts_by_cell = dz_varies && !is_per_box;
    const DropCellCounts volume_count_rule = a_init.countsPerCell();
    const int sd_active_tag = volume_count_rule.usesDensity() ? 1 : a_lev + 1;
    int droplets_per_cell;
    Real par_per_cell;
    Real box_inject_weight = one;
    int box_inject_count = 0;
    if (is_per_box) {
        box_inject_count = a_init.perBoxDropCount();
        box_inject_weight  = a_init.injectedMultiplicity();
        if (box_inject_count == 0) { return; }
        droplets_per_cell  = 1;
        par_per_cell = box_inject_weight;
        Print() << "    Per-box injection: " << box_inject_count
                << " super-droplets at droplet_weight " << box_inject_weight << "\n";
    } else if (counts_by_cell) {
        droplets_per_cell  = 1;
        par_per_cell = one;
        Print() << "    Numbers of physical particles and super droplets per cell follow the physical cell volume\n";
    } else {
        droplets_per_cell  = a_init.dropsPerCell(cell_volume);
        par_per_cell = a_init.physicalCountPerCell(cell_volume);
        Print() << "    Number of physical particles per cell: " << par_per_cell << "\n"
                << "    Number of super droplets per cell: " << droplets_per_cell << "\n";
        if (par_per_cell == 0) { return; }
        if (droplets_per_cell == 0) { return; }
    }

    const int species_total  = m_num_kinds;
    const int aerosol_total = m_num_aerosol_kinds;
    const Real rho_zface_store = m_species_material[m_water_slot]->m_mass_density;
    const int water_index = m_water_slot;
    AMREX_ALWAYS_ASSERT(water_index >= 0);

    const auto sampled_weight = a_init.isSampled();

    iMultiFab droplet_counts( ParticleBoxArray(a_lev),
                                 ParticleDistributionMap(a_lev),
                                 1, 0 );

    if (a_init.m_type == DropInitShape::uniform) {
        if (is_per_box) {
            Print() << "    Scattering super-droplets in box with volume " << a_init.volume() << ".\n";
            setDropletCountPerBox( a_lev, droplet_counts,
                            box_inject_count,
                            a_init.m_particle_region,
                            a_init.sampleSeed(),
                            a_node_heights_ptr );
        } else {
            Print() << "    Adding particles in box with volume " << a_init.volume() << ".\n";
            setDropletCountInBox( a_lev, droplet_counts,
                                     droplets_per_cell,
                                     a_node_heights_ptr,
                                     a_init.m_particle_region,
                                     partial_cell );
        }
    } else if (a_init.m_type == DropInitShape::risingblob) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE( !is_per_box,
            "Per-box injection is not supported for risingblob shape; set particles_per_cell." );
        Print() << "    Adding particles in risingblob with volume: " << a_init.volume() << ".\n";
        setDropletCountInZone( a_lev, droplet_counts,
                                    droplets_per_cell,
                                    a_node_heights_ptr,
                                    a_init.m_particle_region,
                                    partial_cell );
    } else if (a_init.m_type == DropInitShape::null) {
        droplet_counts.setVal(0);
    } else {
        amrex::Print() << "Error: " << getEnumNameString(a_init.m_type)
                        << " is not a valid initialization for "
                        << m_name << " particle species.\n";
        amrex::Error("See error message!");
    }

    iMultiFab exposed;
    if (fill_on_composite && a_lev < finestLevel()) {
        exposed = makeFineMask(droplet_counts, ParticleBoxArray(a_lev+1),
                               GetParGDB()->refRatio(a_lev), 1, 0);
        for (MFIter mfi(droplet_counts); mfi.isValid(); ++mfi) {
            const auto count = droplet_counts.array(mfi);
            const auto mask = exposed.const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (!mask(i,j,k)) { count(i,j,k) = 0; }
            });
        }
    }

    if (counts_by_cell) {
        for (MFIter mfi(droplet_counts); mfi.isValid(); ++mfi) {
            const auto count = droplet_counts.array(mfi);
            const DropCellGeometry zone_volume{dx, (*a_node_heights_ptr)[mfi].const_array(), true};
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (count(i,j,k) > 0) { count(i,j,k) = volume_count_rule.cellDropCount(zone_volume(i,j,k)); }
            });
        }
        if (droplet_counts.sum(0) == 0) { return; }
    }

    iMultiFab offsets( ParticleBoxArray(a_lev),
                       ParticleDistributionMap(a_lev),
                       1, 0 );
    offsets.setVal(0);

    for(MFIter mfi = MakeMFIter(a_lev); mfi.isValid(); ++mfi) {
        const Box& tile_box  = mfi.tilebox();

        int np = 0;
        {
            int ncell = static_cast<int>(droplet_counts[mfi].numPts());
            const int* in = droplet_counts[mfi].dataPtr();
            int* out = offsets[mfi].dataPtr();
            np = Scan::PrefixSum<int>( ncell,
                                       [=] AMREX_GPU_DEVICE (int i) -> int { return in[i]; },
                                       [=] AMREX_GPU_DEVICE (int i, int const &x) { out[i] = x; },
                                       Scan::Type::exclusive,
                                       Scan::retSum );
        }
        auto start_index_arr = offsets[mfi].array();

        auto& particle_tile = DefineAndReturnParticleTile(a_lev, mfi);

        auto current_rank = ParallelDescriptor::MyProc();
        auto nprocs = ParallelDescriptor::NProcs();
        Long pid;
        {
            pid = ParticleType::NextID();
            ParticleType::NextID(pid+np);
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE( static_cast<Long>(pid + np) < LastParticleID,
                                          "Error: overflow on particle id numbers!" );

        auto prev_size = static_cast<Long>(particle_tile.size());
        auto expanded_size = prev_size + np;
        particle_tile.resize(expanded_size);
        auto* aos = &particle_tile.GetArrayOfStructs()[0];
        auto& soa = particle_tile.GetStructOfArrays();
        auto appended_real_data = [&] (int comp)
        {
            return soa.GetRealData(comp).data() + prev_size;
        };

        auto* vx_lane_ptr = appended_real_data(DropRealFields::vx);
        auto* vy_lane_ptr = appended_real_data(DropRealFields::vy);
        auto* vz_lane_ptr = appended_real_data(DropRealFields::vz);
        auto* particle_mass_ptr = appended_real_data(DropRealFields::mass);

        int runtime_int_offset = DropIntFields::ncomps;
        auto* live_tag_ptr = soa.GetIntData(runtime_int_offset+DropIntSoA_RT::active).data() + prev_size;
        int runtime_real_offset = DropRealFields::ncomps;
        auto* radius_field_ptr = appended_real_data(runtime_real_offset+DropRealSoA_RT::radius);
        auto* weight_ptr = appended_real_data(runtime_real_offset+DropRealSoA_RT::droplet_weight);
        auto* fall_speed_ptr = appended_real_data(runtime_real_offset+DropRealSoA_RT::fall_speed_model);
        auto* unique_id_ptr = appended_real_data(runtime_real_offset+DropRealSoA_RT::uid);

        DropSpeciesMassPtrs species_mass_ptrs;
        for (int i = 0; i < species_total; i++) {
            species_mass_ptrs[i] = appended_real_data(full_species_idx(i,aerosol_total,species_total));
        }

        DropAerosolMassPtrs aerosol_mass_ptrs;
        for (int i = 0; i < aerosol_total; i++) {
            aerosol_mass_ptrs[i] = appended_real_data(full_aerosol_idx(i,aerosol_total,species_total));
        }

        Vector<DropDistributionParams> species_params_h(species_total);
        for (int i = 0; i < species_total; i++) {
            species_params_h[i] = a_init.speciesParamsAt(i, m_species_material[i]->m_mass_density, cell_volume, sampled_weight);
        }
        Vector<DropDistributionParams> aero_params_h(aerosol_total);
        for (int i = 0; i < aerosol_total; i++) {
            aero_params_h[i] = a_init.aerosolParamsAt(i, m_aerosol_material[i]->m_mass_density, cell_volume, sampled_weight);
        }

        Gpu::DeviceVector<DropDistributionParams> species_params_d(species_total);
        Gpu::DeviceVector<DropDistributionParams> aero_params_d(aerosol_total);
        Gpu::copy(Gpu::hostToDevice, species_params_h.begin(), species_params_h.end(), species_params_d.begin());
        Gpu::copy(Gpu::hostToDevice, aero_params_h.begin(), aero_params_h.end(), aero_params_d.begin());

        Gpu::DeviceVector<Real> droplet_weight_d(np, zero);

        auto* species_params_ptr = species_params_d.data();
        auto* aero_params_ptr = aero_params_d.data();
        auto* weight_init_ptr = droplet_weight_d.data();

        ParallelForRNG(np, [=] AMREX_GPU_DEVICE (int n, const RandomEngine& engine) noexcept
        {
            DropSampledWeight weight;

            for (int s = 0; s < species_total; s++) {
                Real species_weight = zero;
                species_mass_ptrs[s][n] = DROP_sample_mass_gpu(species_params_ptr[s], engine, species_weight);
                if (sampled_weight && species_params_ptr[s].dist_kind != DropDistributionType::mass_fixed) {
                    weight.add(species_params_ptr[s].dist_kind, species_weight,
                               species_params_ptr[s].count_density*species_params_ptr[s].cell_volume);
                }
            }

            for (int a = 0; a < aerosol_total; a++) {
                Real aero_weight = zero;
                aerosol_mass_ptrs[a][n] = DROP_sample_mass_gpu(aero_params_ptr[a], engine, aero_weight);
                if (sampled_weight) {
                    weight.add(aero_params_ptr[a].dist_kind, aero_weight,
                               aero_params_ptr[a].count_density*aero_params_ptr[a].cell_volume);
                }
            }
            if (sampled_weight) {
                weight_init_ptr[n] = weight.value();
            }
        });

        Gpu::synchronize();

        if (!m_device_props_ready) { setupDeviceProperties(); }
        const ParticleReal* species_density_arr = m_species_density.data();
        const int* species_solubility_arr = m_species_solubility.data();
        const ParticleReal* aerosol_density_arr = m_aerosol_density.data();
        const int* aerosol_solubility_arr = m_aerosol_solubility.data();
        const int* species_ice_nuc_arr = m_species_is_INP.data();
        const int* aero_ice_nuc_arr = m_aerosol_is_INP.data();

        auto weight_arr = droplet_weight_d.data();

        auto droplet_counts_arr = droplet_counts[mfi].array();
        auto place_randomly = m_random_cell_placement;

        auto pdomain = a_init.m_particle_region;

        DropCellGeometry zone_volume{dx, Array4<Real const>{}, dz_varies};
        if (dz_varies) { zone_volume.z_node_heights = (*a_node_heights_ptr)[mfi].const_array(); }
        const auto z_node_heights = zone_volume.z_node_heights;

        ParallelForRNG(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k, const RandomEngine& random_gen) noexcept
        {
            int droplets_in_cell = droplet_counts_arr(i,j,k);
            const bool cell_has_counts = counts_by_cell && (droplets_in_cell > 0);
            const Real par_in_cell = cell_has_counts ? volume_count_rule.numParticles(zone_volume(i,j,k)) : par_per_cell;
            const int  cell_droplet_count  = cell_has_counts ? droplets_in_cell : droplets_per_cell;
            Real num_to_add = par_in_cell;
            const Real par_per_droplet = cell_has_counts ? std::floor(par_in_cell/cell_droplet_count)
                                                      : std::ceil(par_in_cell/cell_droplet_count);
            const Real extra_par_count = cell_has_counts ? par_in_cell - par_per_droplet*cell_droplet_count : zero;

            Real weight_scale = one;
            bool cell_sampled = sampled_weight;
            if (sampled_weight) {
                Real multiplicity_total = zero;
                int start = start_index_arr(i,j,k);
                for (int n = start; n < start+droplets_in_cell; n++) { multiplicity_total += weight_arr[n]; }
                cell_sampled = DROP_sampled_scale(multiplicity_total, par_in_cell, weight_scale);
            }

            int start = start_index_arr(i,j,k);
            for (int n = start; n < start+droplets_in_cell; n++) {

                auto& p = aos[n+prev_size];
                p.id()  = pid + n;
                p.cpu() = current_rank;

                if (partial_cell) {
                    if (itype == DropInitShape::uniform) {
                        if (place_randomly) {
                            p.pos(0) = pdomain.lo(0) + Random(random_gen) * (pdomain.hi(0) - pdomain.lo(0));
                            p.pos(1) = pdomain.lo(1) + Random(random_gen) * (pdomain.hi(1) - pdomain.lo(1));
                            p.pos(2) = pdomain.lo(2) + Random(random_gen) * (pdomain.hi(2) - pdomain.lo(2));
                        } else {
                            p.pos(0) = pdomain.lo(0) + half_value * (pdomain.hi(0) - pdomain.lo(0));
                            p.pos(1) = pdomain.lo(1) + half_value * (pdomain.hi(1) - pdomain.lo(1));
                            p.pos(2) = pdomain.lo(2) + half_value * (pdomain.hi(2) - pdomain.lo(2));
                        }
                    } else if (itype == DropInitShape::risingblob) {
                        if (place_randomly) {
                            ParticleReal u[AMREX_SPACEDIM];
                            ParticleReal L = 0.0;
                            do {
                                u[0] = 2.0*Random(random_gen) - 1.0;
                                u[1] = 2.0*Random(random_gen) - 1.0;
                                u[2] = 2.0*Random(random_gen) - 1.0;
                                L = std::sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]);
                            } while (L <= 1.0e-12);

                            const ParticleReal r = Random(random_gen);
                            const ParticleReal xs[AMREX_SPACEDIM] = {r*u[0]/L, r*u[1]/L, r*u[2]/L};
                            p.pos(0) = pdomain.lo(0) + pdomain.hi(0) * xs[0];
                            p.pos(1) = pdomain.lo(1) + pdomain.hi(1) * xs[1];
                            p.pos(2) = pdomain.lo(2) + pdomain.hi(2) * xs[2];
                        } else {
                            p.pos(0) = pdomain.lo(0);
                            p.pos(1) = pdomain.lo(1);
                            p.pos(2) = pdomain.lo(2);
                        }
                    }
                    if (dz_varies) {
                        p.pos(2) = static_cast<ParticleReal>(ATMSIM::ParticleCoordMap::coord_from_height(
                            p.pos(0), p.pos(1), p.pos(2), plo, dxi, z_node_heights, k_max));
                    }
                } else {
                    if (place_randomly) {
                        p.pos(0) = plo[0] + (i + Random(random_gen))*dx[0];
                        p.pos(1) = plo[1] + (j + Random(random_gen))*dx[1];
                        p.pos(2) = plo[2] + (k + Random(random_gen))*dx[2];
                    } else {
                        p.pos(0) = plo[0] + (i + half_value)*dx[0];
                        p.pos(1) = plo[1] + (j + half_value)*dx[1];
                        p.pos(2) = plo[2] + (k + half_value)*dx[2];
                    }
                }

                live_tag_ptr[n] = sd_active_tag;
                vx_lane_ptr[n] = vy_lane_ptr[n] = vz_lane_ptr[n] = zero;

                if (is_per_box) {
                    weight_ptr[n] = box_inject_weight;
                } else {
                    Real weight_this_droplet = 0;
                    if (cell_sampled) {
                        weight_this_droplet = std::ceil(weight_arr[n] * weight_scale);
                    } else {
                        weight_this_droplet = par_per_droplet + ((n - start < extra_par_count) ? one : zero);
                    }
                    if (weight_this_droplet < num_to_add) {
                        weight_ptr[n] = weight_this_droplet;
                    } else {
                        weight_ptr[n] = num_to_add;
                    }
                    num_to_add -= static_cast<Real>(weight_ptr[n]);
                    if (weight_ptr[n] == 0) { weight_ptr[n] = 1; }
                }


                radius_field_ptr[n] = drop_eff_radius( n, water_index,
                                                     rho_zface_store,
                                                     species_total, aerosol_total,
                                                     species_solubility_arr, aerosol_solubility_arr,
                                                     species_mass_ptrs, aerosol_mass_ptrs,
                                                     species_density_arr, aerosol_density_arr );
                particle_mass_ptr[n] = drop_total_mass( n, species_total, aerosol_total, species_mass_ptrs, aerosol_mass_ptrs);

                fall_speed_ptr[n] = zero;
                unique_id_ptr[n] = ParticleReal((pid+n-1)*nprocs + current_rank + 1);
            }
        });

        Gpu::synchronize();

        if (m_ice_slot >= 0) {
            auto* freezing_temp_ptr = appended_real_data(full_ice_freeze_temp_idx(aerosol_total,species_total));
            auto* a_ptr = appended_real_data(full_ice_a_axis_idx(aerosol_total,species_total));
            auto* c_ptr = appended_real_data(full_ice_c_axis_idx(aerosol_total,species_total));
            auto* rime_mass_ptr = appended_real_data(full_ice_rime_mass_idx(aerosol_total,species_total));
            auto* monomer_count_ptr = appended_real_data(full_ice_monomer_count_idx(aerosol_total,species_total));
            const auto ice_index = m_ice_slot;
            const Real ice_mat_density = (a_init.m_ice_apparent_density > Real(0.0)
                                ? a_init.m_ice_apparent_density
                                : m_species_material[m_ice_slot]->m_mass_density);

            IceNucSiteParams ice_nuc_params;

            ParallelForRNG(np, [=] AMREX_GPU_DEVICE(int i, const RandomEngine& random_gen)
            {
                auto ICE_NUC_AREA = drop_ice_nuc_surface_area(i, species_total, aerosol_total,
                                                  species_ice_nuc_arr, aero_ice_nuc_arr,
                                                  species_mass_ptrs, aerosol_mass_ptrs,
                                                  species_density_arr, aerosol_density_arr);

                (void)Random(random_gen);
                (void)Random(random_gen);
                auto u = Random(random_gen);
                freezing_temp_ptr[i] = ice_nuc_params.sample_freeze_temp(u, ICE_NUC_AREA);

                auto mass = species_mass_ptrs[ice_index][i];
                a_ptr[i] = c_ptr[i] = std::cbrt(mass/(sphere_volume_factor*ice_mat_density));
                rime_mass_ptr[i] = 0.0;
                monomer_count_ptr[i] = (mass > 0 ? 1.0 : 0.0);
            });
            Gpu::synchronize();
        } else {
            auto* freezing_temp_ptr = appended_real_data(full_ice_freeze_temp_idx(aerosol_total,species_total));
            auto* a_ptr = appended_real_data(full_ice_a_axis_idx(aerosol_total,species_total));
            auto* c_ptr = appended_real_data(full_ice_c_axis_idx(aerosol_total,species_total));
            auto* rime_mass_ptr = appended_real_data(full_ice_rime_mass_idx(aerosol_total,species_total));
            auto* monomer_count_ptr = appended_real_data(full_ice_monomer_count_idx(aerosol_total,species_total));
            ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) noexcept
            {
                freezing_temp_ptr[i] = a_ptr[i] = c_ptr[i] = rime_mass_ptr[i] = monomer_count_ptr[i] = ParticleReal(0);
            });
            Gpu::synchronize();
        }
    }

    return;
}

