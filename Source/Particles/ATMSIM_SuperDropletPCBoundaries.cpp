#include "ATMSIM_CloudDropPC.H"


#include <AMReX_TracerParticle_mod_K.H>
#include "ATMSIM_InterpolationUtils.H"

using namespace amrex;
using namespace CloudDropPCDefn;


void CloudDropPC::applyEdgeRules ( int                   a_lev,
                                              const Vector<UniqueFabPtr>&  a_nodal_z_coords,
                                              const FaceBoundaryArr&      a_face_bc_kinds,
                                              const bool            a_replenish )
{
    BL_PROFILE("CloudDropPC::applyEdgeRules()");
    const Long boundary_inflow_count = processEdgeCrossings(a_lev, a_face_bc_kinds, a_replenish);
    Redistribute();
    if (boundary_inflow_count > 0) { setInflowWeight(a_nodal_z_coords); }
}

Long CloudDropPC::processEdgeCrossings ( int              a_lev,
                                              const FaceBoundaryArr& a_face_bc_kinds,
                                              const bool       a_replenish )
{
    BL_PROFILE("CloudDropPC::processEdgeCrossings()");

    const auto process_context = assembleProcessContext(a_lev);
    const auto keep_inactive = m_keep_inactive_drops;
    const bool dz_varies = m_nonuniform_dz;

    Real droplet_weight = -one;
    if (!dz_varies) {
        int droplets_per_cell = m_num_cloud_drops_per_cell;
        Real par_per_cell = zero;
        for (int i = 0; i < m_num_populations; i++) {
            par_per_cell += m_initial_populations[i]->physicalCountPerCell(process_context.cell_volume);
        }
        droplet_weight = (droplets_per_cell > 0 ? par_per_cell / droplets_per_cell : zero);
    }

    Long deactivated_global_count = 0;
    Long inflow_global_count = 0;

    visitParticleTiles(a_lev, process_context,
        [&](ParIterType&  , int  , ParticleType* p_pbox,
            const DropletProcess::ParticleFieldPtrs& ptrs,
            const DropletProcess::ProcessSetup& ctx)
    {
        Gpu::Buffer<Long> deactivated_tally({0});
        auto* deactivated_tally_ptr = deactivated_tally.data();
        Gpu::Buffer<Long> inflow_tally({0});
        auto* inflow_tally_ptr = dz_varies ? inflow_tally.data() : nullptr;

        ParallelFor(ptrs.num_particles, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }
            if (ptrs.live_tag_ptr[i] == 0) { return; }

            {
                const auto z_ground_mf = ctx.plo[2];
                if (p.pos(2) < z_ground_mf) {
                    p.pos(2) = z_ground_mf + Real(0.01)*ctx.dx[2];
                    ptrs.vel_comp_ptrs[0][i] = ptrs.vel_comp_ptrs[1][i] = ptrs.vel_comp_ptrs[2][i] = ptrs.fall_speed_ptr[i] = zero;
                    ptrs.live_tag_ptr[i] = 0;
                    if ((!a_replenish) && (!keep_inactive)) { p.id() = -1; }
                    Gpu::Atomic::Add(deactivated_tally_ptr, Long(1));
                }
            }

            {
                const auto z_roof_val = ctx.phi[2];
                if (p.pos(2) > z_roof_val) {
                    p.pos(2) = z_roof_val - ctx.dx[2];
                    ptrs.vel_comp_ptrs[0][i] = ptrs.vel_comp_ptrs[1][i] = ptrs.vel_comp_ptrs[2][i] = ptrs.fall_speed_ptr[i] = zero;
                    ptrs.live_tag_ptr[i] = 0;
                    if ((!a_replenish) && (!keep_inactive)) { p.id() = -1; }
                    Gpu::Atomic::Add(deactivated_tally_ptr, Long(1));
                }
            }

            for (int d = 0; d < 2; d++) {

                auto x_min = ctx.plo[d];
                auto x_max = ctx.phi[d];

                auto bc_lo = a_face_bc_kinds[Orientation(d,Orientation::low)];
                auto bc_hi = a_face_bc_kinds[Orientation(d,Orientation::high)];

                if (p.pos(d) < x_min) {

                    if ((bc_lo == ATMSIM_BC::inviscid_wall) || (bc_lo == ATMSIM_BC::viscous_wall)) {

                        p.pos(d) = x_min + Real(0.01)*ctx.dx[d];
                        ptrs.vel_comp_ptrs[0][i] = ptrs.vel_comp_ptrs[1][i] = ptrs.vel_comp_ptrs[2][i] = ptrs.fall_speed_ptr[i] = zero;
                        ptrs.live_tag_ptr[i] = 0;
                        if ((!a_replenish) && (!keep_inactive)) { p.id() = -1; }
                        Gpu::Atomic::Add(deactivated_tally_ptr, Long(1));

                    } else {

                        auto delta = x_min - p.pos(d);
                        p.pos(d) = x_max - delta;
                        if (!ctx.is_periodic[d]) {
                            ptrs.vel_comp_ptrs[0][i] = ptrs.vel_comp_ptrs[1][i] = ptrs.vel_comp_ptrs[2][i] = ptrs.fall_speed_ptr[i] = zero;

                            for (int ctr = 0; ctr < ctx.n_species; ctr++) {
                                ptrs.species_mass_ptrs[ctr][i] = zero;
                            }

                            ptrs.weight_ptr[i]  = droplet_weight;
                            if (inflow_tally_ptr) { Gpu::Atomic::Add(inflow_tally_ptr, Long(1)); }
                            ptrs.a_ptr[i]     = zero;
                            ptrs.c_ptr[i]     = zero;
                            ptrs.rime_mass_ptr[i] = zero;
                            ptrs.monomer_count_ptr[i] = zero;

                            CloudDropPC::refreshDropAttributes(
                                i, ptrs.radius_field_ptr, ptrs.particle_mass_ptr, ctx.water_idx, ctx.liquid_rho_val,
                                ctx.n_species, ctx.num_aerosol_kinds, ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                                ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs, ptrs.species_density_arr, ptrs.aerosol_density_arr);
                        }

                    }

                } else if (p.pos(d) > x_max) {

                    if ((bc_hi == ATMSIM_BC::inviscid_wall) || (bc_hi == ATMSIM_BC::viscous_wall)) {

                        p.pos(d) = x_max - Real(0.01)*ctx.dx[d];
                        ptrs.vel_comp_ptrs[0][i] = ptrs.vel_comp_ptrs[1][i] = ptrs.vel_comp_ptrs[2][i] = ptrs.fall_speed_ptr[i] = zero;
                        ptrs.live_tag_ptr[i] = 0;
                        if ((!a_replenish) && (!keep_inactive)) { p.id() = -1; }
                        Gpu::Atomic::Add(deactivated_tally_ptr, Long(1));

                    } else {

                        auto delta = p.pos(d) - x_max;
                        p.pos(d) = x_min + delta;
                        if (!ctx.is_periodic[d]) {
                            ptrs.vel_comp_ptrs[0][i] = ptrs.vel_comp_ptrs[1][i] = ptrs.vel_comp_ptrs[2][i] = ptrs.fall_speed_ptr[i] = zero;

                            for (int ctr = 0; ctr < ctx.n_species; ctr++) {
                                ptrs.species_mass_ptrs[ctr][i] = zero;
                            }

                            ptrs.weight_ptr[i]  = droplet_weight;
                            if (inflow_tally_ptr) { Gpu::Atomic::Add(inflow_tally_ptr, Long(1)); }
                            ptrs.a_ptr[i]     = zero;
                            ptrs.c_ptr[i]     = zero;
                            ptrs.rime_mass_ptr[i] = zero;
                            ptrs.monomer_count_ptr[i] = zero;

                            CloudDropPC::refreshDropAttributes(
                                i, ptrs.radius_field_ptr, ptrs.particle_mass_ptr, ctx.water_idx, ctx.liquid_rho_val,
                                ctx.n_species, ctx.num_aerosol_kinds, ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                                ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs, ptrs.species_density_arr, ptrs.aerosol_density_arr);
                        }

                    }

                }

            }
        });
        Gpu::synchronize();
#ifdef AMREX_USE_OMP
#pragma omp atomic
#endif
        deactivated_global_count += *(deactivated_tally.copyToHost());
        if (dz_varies) {
#ifdef AMREX_USE_OMP
#pragma omp atomic
#endif
            inflow_global_count += *(inflow_tally.copyToHost());
        }
    });

    ParallelDescriptor::ReduceLongSum( &deactivated_global_count, 1 );
    if (dz_varies) { ParallelDescriptor::ReduceLongSum( &inflow_global_count, 1 ); }
    Print() << "CloudDropPC(" << m_name << "): "
            << "deactivated " << deactivated_global_count << " super-droplets at boundaries.\n";
    return inflow_global_count;
}

void CloudDropPC::setInflowWeight ( const Vector<UniqueFabPtr>& a_nodal_z_coords )
{
    BL_PROFILE("CloudDropPC::setInflowWeight()");

    const auto init_rules_d = uploadCellCounts();
    const DropCellCounts* init_rules = init_rules_d.data();
    const int init_rule_count = static_cast<int>(init_rules_d.size());

    for (int lev = 0; lev <= finestLevel(); lev++) {
        const auto& geom = Geom(lev);
        const auto plo = geom.ProbLoArray();
        const auto dxi = geom.InvCellSizeArray();
        const auto dx = geom.CellSizeArray();
        const auto domain = geom.Domain();
        const UniqueFabPtr& phys_z_nodes = a_nodal_z_coords[lev];

        visitParticleTiles(lev,
            [&](ParIterType&  , int grid, ParticleType* p_pbox,
                const DropletProcess::ParticleFieldPtrs& ptrs, int np)
        {
            const DropCellGeometry zone_volume{dx, (*phys_z_nodes)[grid].const_array(), true};
            ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) noexcept
            {
                const ParticleType& p = p_pbox[i];
                if (p.id() <= 0) { return; }
                if (ptrs.weight_ptr[i] >= zero) { return; }
                const auto iv = getParticleCell(p, plo, dxi, domain);
                ptrs.weight_ptr[i] = DROP_init_multiplicity(init_rules, init_rule_count, zone_volume(iv[0],iv[1],iv[2]));
            });
        });
    }
}

