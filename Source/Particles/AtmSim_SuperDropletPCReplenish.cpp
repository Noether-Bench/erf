#include <algorithm>
#include <numeric>
#include <random>
#include <AMReX_PlotFileUtil.H>
#include "ATMSIM_CloudDropPC.H"
#include "ATMSIM_InterpolationUtils.H"


using namespace amrex;
using namespace CloudDropPCDefn;

void CloudDropPC::replenish ( const int             a_lev,
                               const Vector<UniqueFabPtr>&  a_nodal_z_coords,
                               const int             a_iteration,
                               const double                               a_step_size,
                               const bool            a_replenish )
{
    BL_PROFILE("CloudDropPC::replenish()");

    amrex::ignore_unused(a_iteration, a_step_size);

    const auto deact_sd_count = DeactivatedDropletCount();
    const auto drop_count = NumDroplets();
    const auto deact_fraction = (drop_count > 0 ? static_cast<Real>(deact_sd_count)/static_cast<Real>(drop_count) : Real(0));

    int flag = 0;
    if (deact_fraction > m_deactivation_threshold) { flag = 1; }
    ParallelDescriptor::ReduceIntMax( &flag, 1 );
    if (!flag) { return; }

    if (m_keep_inactive_drops) {
        const auto& geom = Geom(a_lev);

        std::string name = "deactivated_tally";
        this->ConvertCoordToHeight(a_nodal_z_coords);
        auto tmp = this->make_alike<amrex::PinnedArenaAllocator>();
        tmp.copyParticles(*this, [=] AMREX_GPU_HOST_DEVICE (const ParticleTileType::ConstParticleTileDataType& a_src_data, int i)
                          {
                              auto ai = a_src_data.m_runtime_idata[DropIntSoA_RT::active][i];
                              return (ai == 0);
                          }, true);
        this->ConvertHeightToCoord(a_nodal_z_coords);

        char step_label[12]; snprintf(step_label, sizeof(step_label), "%05d", a_iteration+1);
        std::string fname = "deac_SD_" + std::string(step_label);
        amrex::Print() << "Writing deactivated particles to " << fname << "\n";
        amrex::Vector<std::string> placeholder_var_names(1,"dummy_var");
        WriteSingleLevelPlotfile(fname, m_inactive_output_field, placeholder_var_names, geom, a_iteration*a_step_size, a_iteration );
        {
            std::ofstream jobInfoStream;
            std::string JobInfoPath = fname;
            JobInfoPath += "/job_info";
            jobInfoStream.open(JobInfoPath.c_str(), std::ios::out);
            jobInfoStream << "AMReX\n";
            jobInfoStream.close();
        }
        tmp.WritePlotFile(fname, name, this->varNames());
    }

    if (a_replenish) {

        const int init_pick_idx = Random_int(m_num_populations);

        Print() << "CloudDropPC(" << m_name << "): "
                << "recycling " << deact_sd_count << " super-droplets "
                << "based on initialization #" << init_pick_idx << ".\n";

        const auto init_spec = *(m_initial_populations[init_pick_idx]);
        const auto sampled_weight = init_spec.isSampled();

        const auto process_context = assembleProcessContext(a_lev);
        const auto cell_size_h = Geom(a_lev).CellSize();
        const Real cell_volume = m_nonuniform_dz ? typicalCellVolume(a_lev, *a_nodal_z_coords[a_lev])
                                               : cell_size_h[0]*cell_size_h[1]*cell_size_h[2];

        const Box& dom = Geom(a_lev).Domain();
        const int  k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);
        const UniqueFabPtr& phys_z_nodes = a_nodal_z_coords[a_lev];

        Real mult_mean = zero;
        int replenish_tag = a_lev + 1;
        if (m_nonuniform_dz) {
            const auto init_rules = gatherCellCountsHost();
            mult_mean = DROP_init_multiplicity(init_rules.data(), static_cast<int>(init_rules.size()), cell_volume);
            for (const auto& c : init_rules) { if (c.usesDensity()) { replenish_tag = 1; } }
        } else {
            const int droplets_per_cell = m_num_cloud_drops_per_cell;
            Real par_per_cell = zero;
            for (int i = 0; i < m_num_populations; i++) {
                par_per_cell += m_initial_populations[i]->physicalCountPerCell(cell_volume);
            }
            mult_mean = par_per_cell / droplets_per_cell;
        }

        Long replenish_count_total = 0;

        const auto x_min = m_replenish_xmin;
        const auto x_max = m_replenish_xmax;
        const auto y_min = m_replenish_ymin;
        const auto y_max = m_replenish_ymax;
        const auto z_min = m_replenish_zmin;
        const auto z_max = m_replenish_zmax;

        visitParticleTiles(a_lev, process_context,
            [&,one_dev=one,zero_dev=zero](ParIterType&  , int grid, ParticleType* p_pbox,
                const DropletProcess::ParticleFieldPtrs& ptrs,
                const DropletProcess::ProcessSetup& ctx)
        {
            const int np = ptrs.num_particles;
            auto zheight_fn = (*phys_z_nodes)[grid].array();
            const Box& zbx = (*phys_z_nodes)[grid].box();
            const Real grid_x_lo = ctx.plo[0] + Real(zbx.smallEnd(0)  )/ctx.dxi[0];
            const Real grid_x_hi = ctx.plo[0] + Real(zbx.bigEnd(0)    )/ctx.dxi[0];
            const Real grid_y_lo = ctx.plo[1] + Real(zbx.smallEnd(1)  )/ctx.dxi[1];
            const Real grid_y_hi = ctx.plo[1] + Real(zbx.bigEnd(1)    )/ctx.dxi[1];

            Gpu::DeviceVector<Real> aerosol_mass_dev(ctx.num_aerosol_kinds*np);
            Gpu::DeviceVector<Real> droplet_weight_d(np);
            ParticleReal weight_scale = one_dev;
#ifdef AMREX_USE_OMP
#pragma omp critical (sdm_recycle_rndeng)
#endif
            {
                Vector<Real> multiplicity_host(np, zero_dev);
                Vector<DropSampledWeight> weight_host(sampled_weight ? np : 0);
                Vector<Real> weight_aero(sampled_weight ? np : 0);
                const Real ndv = init_spec.m_number_density * cell_volume;
                for (int i = 0; i < ctx.num_aerosol_kinds; i++) {
                    Vector<Real> aerosol_mass_host;
                    if (sampled_weight) {
                        std::fill(weight_aero.begin(), weight_aero.end(), zero_dev);
                        init_spec.fillAerosolSamples( aerosol_mass_host,
                                                       weight_aero,
                                                       cell_volume,
                                                       i,
                                                       np,
                                                       m_aerosol_material[i]->m_mass_density,
                                                       m_random_engine );
                        for (int n = 0; n < np; n++) {
                            weight_host[n].add(init_spec.m_aerosol_init_kind[i], weight_aero[n], ndv);
                        }
                    } else {
                        init_spec.fillAerosolSamples( aerosol_mass_host,
                                                       i,
                                                       np,
                                                       m_aerosol_material[i]->m_mass_density,
                                                       m_random_engine );
                    }
                    Gpu::copy( Gpu::hostToDevice,
                               aerosol_mass_host.begin(),
                               aerosol_mass_host.end(),
                               aerosol_mass_dev.begin() + (i*np) );
                }
                if (sampled_weight) {
                    for (int n = 0; n < np; n++) {
                        multiplicity_host[n] = weight_host[n].value();
                    }
                    const ParticleReal multiplicity_total = std::accumulate(multiplicity_host.begin(),
                                                                            multiplicity_host.end(),
                                                                            ParticleReal(zero_dev));
                    Real scale = one_dev;
                    if (DROP_sampled_scale(Real(multiplicity_total), np * mult_mean, scale)) {
                        weight_scale = scale;
                    } else {
                        std::fill(multiplicity_host.begin(), multiplicity_host.end(), one_dev);
                        weight_scale = mult_mean;
                    }
                    Gpu::copy( Gpu::hostToDevice,
                               multiplicity_host.begin(),
                               multiplicity_host.end(),
                               droplet_weight_d.begin() );
                }
            }
            Gpu::synchronize();

            auto aerosol_mass_data = aerosol_mass_dev.data();
            auto weight_arr = droplet_weight_d.data();

            Gpu::Buffer<Long> replenish_count_buf({0});
            auto* replenish_count_ptr = replenish_count_buf.data();

            ParallelForRNG(np, [=] AMREX_GPU_DEVICE (int i, const RandomEngine& random_gen) noexcept
            {
                ParticleType& p = p_pbox[i];
                if (p.id() <= 0) { return; }
                if (ptrs.live_tag_ptr[i] > 0) { return; }

                const Real x_new = x_min + Random(random_gen)*(x_max - x_min);
                const Real y_new = y_min + Random(random_gen)*(y_max - y_min);
                const Real z_draw = z_min + Random(random_gen)*(z_max - z_min);
                p.pos(0) = static_cast<ParticleReal>(x_new);
                p.pos(1) = static_cast<ParticleReal>(y_new);
                const Real x_ter_val = amrex::min(amrex::max(x_new, grid_x_lo), grid_x_hi);
                const Real y_ter_val = amrex::min(amrex::max(y_new, grid_y_lo), grid_y_hi);
                const Real zeta_provis = ATMSIM::ParticleCoordMap::coord_from_height(x_ter_val, y_ter_val, z_draw,
                                                                     ctx.plo, ctx.dxi, zheight_fn, k_max);
                p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                    amrex::Clamp(zeta_provis, ctx.plo[AMREX_SPACEDIM-1] + half_value*ctx.dx[AMREX_SPACEDIM-1],
                                            ctx.phi[AMREX_SPACEDIM-1] - half_value*ctx.dx[AMREX_SPACEDIM-1]));

                ptrs.vel_comp_ptrs[0][i] = ptrs.vel_comp_ptrs[1][i] = ptrs.vel_comp_ptrs[2][i] = ptrs.fall_speed_ptr[i] = zero;
                ptrs.vel_comp_ptrs[AMREX_SPACEDIM-1][i] = static_cast<ParticleReal>(z_draw);

                for (int ctr = 0; ctr < ctx.n_species; ctr++) {
                    ptrs.species_mass_ptrs[ctr][i] = zero;
                }
                auto seed_radius = Real(1.0e-15);
                auto water_content = sphere_volume_factor
                                 * seed_radius*seed_radius*seed_radius*ctx.liquid_rho_val;
                ptrs.species_mass_ptrs[ctx.water_idx][i] = water_content;

                ptrs.a_ptr[i] = zero;
                ptrs.c_ptr[i] = zero;
                ptrs.rime_mass_ptr[i] = zero;
                ptrs.monomer_count_ptr[i] = zero;

                auto j = Random_int(np, random_gen);
                for (int ctr = 0; ctr < ctx.num_aerosol_kinds; ctr++) {
                    ptrs.aerosol_mass_ptrs[ctr][i] = aerosol_mass_data[ctr*np+j];
                }
                if (sampled_weight) { ptrs.weight_ptr[i] = std::ceil(weight_arr[j] * weight_scale); }
                else { ptrs.weight_ptr[i] = mult_mean; }

                CloudDropPC::refreshDropAttributes(
                    i, ptrs.radius_field_ptr, ptrs.particle_mass_ptr, ctx.water_idx, ctx.liquid_rho_val,
                    ctx.n_species, ctx.num_aerosol_kinds, ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                    ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs, ptrs.species_density_arr, ptrs.aerosol_density_arr);

                ptrs.live_tag_ptr[i] = -replenish_tag;

                Gpu::Atomic::Add(replenish_count_ptr, Long(1));
            });
            Gpu::synchronize();
#ifdef AMREX_USE_OMP
#pragma omp atomic
#endif
            replenish_count_total += *(replenish_count_buf.copyToHost());
        });

        ParallelDescriptor::ReduceLongSum( &replenish_count_total, 1 );
        Print() << "    recycled " << replenish_count_total << " super-droplets.\n";

        Redistribute();
        if (replenish_count_total > 0) { placeReplenishedParticles(a_nodal_z_coords); }

    } else {

        amrex::Print() << "Removing inactive particles.\n";

        const auto process_context = assembleProcessContext(a_lev);

        visitParticleTiles(a_lev, process_context,
            [&](ParIterType&  , int  , ParticleType* p_pbox,
                const DropletProcess::ParticleFieldPtrs& ptrs,
                const DropletProcess::ProcessSetup&  )
        {
            ParallelForRNG(ptrs.num_particles, [=] AMREX_GPU_DEVICE (int i, const RandomEngine&  ) noexcept
            {
                ParticleType& p = p_pbox[i];
                if (p.id() <= 0) { return; }
                if (ptrs.live_tag_ptr[i] == 0) { p.id() = -1; }
            });
        });

        Redistribute();
    }
}

void CloudDropPC::placeReplenishedParticles ( const Vector<UniqueFabPtr>& a_nodal_z_coords )
{
    BL_PROFILE("CloudDropPC::placeReplenishedParticles()");

    const int pass_limit = 8;
    for (int pass = 0; pass < pass_limit; pass++) {

        Long pending_total = 0;

        for (int lev = 0; lev <= finestLevel(); lev++) {

            const auto process_context = assembleProcessContext(lev);
            const Box& dom = Geom(lev).Domain();
            const int  k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);
            const UniqueFabPtr& phys_z_nodes = a_nodal_z_coords[lev];

            visitParticleTiles(lev, process_context,
                [&](ParIterType&  , int grid, ParticleType* p_pbox,
                    const DropletProcess::ParticleFieldPtrs& ptrs,
                    const DropletProcess::ProcessSetup& ctx)
            {
                const auto zheight_fn = (*phys_z_nodes)[grid].const_array();
                const int zbox_lo = amrex::max(0,     zheight_fn.begin[2]);
                const int zbox_hi = amrex::min(k_max, zheight_fn.end[2] - 2);

                Gpu::Buffer<Long> pending_count_buf({0});
                auto* pending_count_ptr = pending_count_buf.data();

                ParallelFor(ptrs.num_particles, [=] AMREX_GPU_DEVICE (int i) noexcept
                {
                    ParticleType& p = p_pbox[i];
                    if (p.id() <= 0) { return; }
                    if (ptrs.live_tag_ptr[i] >= 0) { return; }

                    const Real x = static_cast<Real>(p.pos(0));
                    const Real y = static_cast<Real>(p.pos(1));
                    const Real z = static_cast<Real>(ptrs.vel_comp_ptrs[AMREX_SPACEDIM-1][i]);
                    const Real zeta = ATMSIM::ParticleCoordMap::coord_from_height(x, y, z, ctx.plo, ctx.dxi, zheight_fn, k_max);

                    const bool below = (zbox_lo > 0)
                        && (z < ATMSIM::ParticleCoordMap::face_height_at(x, y, zbox_lo, ctx.plo, ctx.dxi, zheight_fn));
                    const bool above = (zbox_hi < k_max)
                        && (z >= ATMSIM::ParticleCoordMap::face_height_at(x, y, zbox_hi+1, ctx.plo, ctx.dxi, zheight_fn));

                    if (below || above) {
                        p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                            amrex::Clamp(zeta, ctx.plo[AMREX_SPACEDIM-1] + half_value*ctx.dx[AMREX_SPACEDIM-1],
                                               ctx.phi[AMREX_SPACEDIM-1] - half_value*ctx.dx[AMREX_SPACEDIM-1]));
                        Gpu::Atomic::Add(pending_count_ptr, Long(1));
                    } else {
                        p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(zeta);
                        ptrs.vel_comp_ptrs[AMREX_SPACEDIM-1][i] = zero;
                        ptrs.live_tag_ptr[i] = -ptrs.live_tag_ptr[i];
                    }
                });
                Gpu::synchronize();
#ifdef AMREX_USE_OMP
#pragma omp atomic
#endif
                pending_total += *(pending_count_buf.copyToHost());
            });
        }

        ParallelDescriptor::ReduceLongSum( &pending_total, 1 );
        Redistribute();
        if (pending_total == 0) { return; }
    }
    amrex::Abort("CloudDropPC::placeReplenishedParticles() - recycled super-droplets still unplaced after "
                 + std::to_string(pass_limit) + " passes");
}

