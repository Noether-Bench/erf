#include <ATMSIMPC.H>


#include <AMReX_ParmParse.H>

using namespace amrex;

void ATMSIMPC::loadParams ()
{
    BL_PROFILE("ATMSIMPC::loadParams");

    ParmParse pp(m_name);

    m_seeding_kind = AtmSimParticleInitializations::fill_region_uniform;
    if (m_run_options.use_init_inputs) {
        pp.query("initial_distribution_type", m_seeding_kind);
    }

    if (m_run_options.use_init_inputs &&
        m_seeding_kind == AtmSimParticleInitializations::fill_region_uniform)
    {
        Vector<Real> seed_region_lo(AMREX_SPACEDIM);
        Vector<Real> seed_region_hi(AMREX_SPACEDIM);

        for (int i = 0; i < AMREX_SPACEDIM; i++) { seed_region_lo[i] = Geom(0).ProbLo(i); }
        for (int i = 0; i < AMREX_SPACEDIM; i++) { seed_region_hi[i] = Geom(0).ProbHi(i); }

        pp.queryAdd("seed_region_lo", seed_region_lo, AMREX_SPACEDIM);
        AMREX_ASSERT(seed_region_lo.size() == AMREX_SPACEDIM);

        pp.queryAdd("seed_region_hi", seed_region_hi, AMREX_SPACEDIM);
        AMREX_ASSERT(seed_region_hi.size() == AMREX_SPACEDIM);

        m_seed_region.setLo(seed_region_lo);
        m_seed_region.setHi(seed_region_hi);

        jitter_in_cell = true;
        pp.query("jitter_in_cell", jitter_in_cell);
    }

    m_seed_per_cell = 1;
    if (m_run_options.use_init_inputs) {
        pp.query("initial_particles_per_cell", m_seed_per_cell);
    }

    m_transport_by_flow = true;
    pp.query("advect_with_flow", m_transport_by_flow);

    m_transport_by_gravity = m_run_options.gravity_transport_enabled;
    pp.query("gravity_transport_enabled", m_transport_by_gravity);

    m_release_start_time = zero;
    pp.query("start_time", m_release_start_time);

    m_stable_redistribute = false;
    pp.query("stable_redistribute", m_stable_redistribute);

    if (m_stable_redistribute) {
        Print() << "Note: using stable Redistribute() for particle container " << m_name << ".\n";
    }
    setStableRedistribute(m_stable_redistribute);

    {
        int verbose = 0;
        pp.query("verbose", verbose);
        SetVerbose(verbose);
    }

    return;
}

void ATMSIMPC::SeedParticles (const double time, const std::unique_ptr<MultiFab>& a_node_heights_ptr)
{
    BL_PROFILE("ATMSIMPC::SeedParticles");

    if (time >= m_release_start_time && !m_initialized) {
        if (m_seeding_kind == AtmSimParticleInitializations::fill_region_uniform) {
            seedUniformInRegion( a_node_heights_ptr , m_seed_region );
        } else {
            Print() << "Error: " << m_seeding_kind
                    << " is not a valid initialization for "
                    << m_name << " particle species.\n";
            Error("See error message!");
        }
        m_initialized = true;
    }
}

void ATMSIMPC::seedUniformInRegion (const std::unique_ptr<MultiFab>& a_node_heights_ptr,
                                                         const RealBox& seed_domain)
{
    BL_PROFILE("ATMSIMPC::seedUniformInRegion");

    const int lev = 0;
    const auto dx = Geom(lev).CellSizeArray();
    const auto plo = Geom(lev).ProbLoArray();

    const Real region_lo0 = seed_domain.lo(0), region_lo1 = seed_domain.lo(1), region_lo2 = seed_domain.lo(2);
    const Real region_hi0 = seed_domain.hi(0), region_hi1 = seed_domain.hi(1), region_hi2 = seed_domain.hi(2);

    int particles_per_cell = m_seed_per_cell;

    iMultiFab num_particles( ParticleBoxArray(lev),
                             ParticleDistributionMap(lev),
                             1, 0 );
    num_particles.setVal(0);
    for(MFIter mfi = MakeMFIter(lev); mfi.isValid(); ++mfi) {
        const Box& tile_box  = mfi.tilebox();
        auto per_cell_count_arr = num_particles[mfi].array();
        if (a_node_heights_ptr) {
            const auto height_arr = (*a_node_heights_ptr)[mfi].array();
            ParallelFor(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real x  = plo[0] + (i + half_value)*dx[0];
                Real y  = plo[1] + (j + half_value)*dx[1];
                Real zh = Real(0.125) * (height_arr(i,j  ,k  ) + height_arr(i+1,j  ,k  ) +
                                   height_arr(i,j+1,k  ) + height_arr(i+1,j+1,k  ) +
                                   height_arr(i,j  ,k+1) + height_arr(i+1,j  ,k+1) +
                                   height_arr(i,j+1,k+1) + height_arr(i+1,j+1,k+1) );

                Real z = zh;

                bool in_box = AMREX_D_TERM(   (x >= region_lo0) && (x < region_hi0),
                                           && (y >= region_lo1) && (y < region_hi1),
                                           && (z >= region_lo2) && (z < region_hi2) );
                if (in_box) {
                    per_cell_count_arr(i,j,k) = particles_per_cell;
                }
            });

        } else {
            ParallelFor(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real x = plo[0] + (i + half_value)*dx[0];
                Real y = plo[1] + (j + half_value)*dx[1];
                Real z = plo[2] + (k + half_value)*dx[2];
                bool in_box = AMREX_D_TERM(   (x >= region_lo0) && (x < region_hi0),
                                           && (y >= region_lo1) && (y < region_hi1),
                                           && (z >= region_lo2) && (z < region_hi2) );
                if (in_box) {
                    per_cell_count_arr(i,j,k) = particles_per_cell;
                }
            });
        }
    }

    iMultiFab offsets( ParticleBoxArray(lev),
                       ParticleDistributionMap(lev),
                       1, 0 );
    offsets.setVal(0);

    for(MFIter mfi = MakeMFIter(lev); mfi.isValid(); ++mfi) {
        const Box& tile_box  = mfi.tilebox();

        int np = 0;
        {
            int ncell = num_particles[mfi].numPts();
            const int* in = num_particles[mfi].dataPtr();
            int* out = offsets[mfi].dataPtr();
            np = Scan::PrefixSum<int>( ncell,
                                       [=] AMREX_GPU_DEVICE (int i) -> int { return in[i]; },
                                       [=] AMREX_GPU_DEVICE (int i, int const &x) { out[i] = x; },
                                       Scan::Type::exclusive,
                                       Scan::retSum );
        }
        auto start_index_arr = offsets[mfi].array();

        auto& particle_tile = DefineAndReturnParticleTile(lev, mfi);
        particle_tile.resize(np);
        auto aos = &particle_tile.GetArrayOfStructs()[0];
        auto& soa = particle_tile.GetStructOfArrays();
        auto* vx_lane_ptr = soa.GetRealData(AtmSimParticlesRealIdx::vx).data();
        auto* vy_lane_ptr = soa.GetRealData(AtmSimParticlesRealIdx::vy).data();
        auto* vz_lane_ptr = soa.GetRealData(AtmSimParticlesRealIdx::vz).data();
        auto* particle_mass_ptr = soa.GetRealData(AtmSimParticlesRealIdx::mass).data();
        auto* T_ptr = soa.GetRealData(AtmSimParticlesRealIdx::temperature).data();

        const auto per_cell_count_arr = num_particles[mfi].array();

        auto current_rank = ParallelDescriptor::MyProc();
        Long pid;
        {
            pid = ParticleType::NextID();
            ParticleType::NextID(pid+np);
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE( static_cast<Long>(pid + np) < LastParticleID,
                                          "Error: overflow on particle id numbers!" );

        if (jitter_in_cell) {

            ParallelForRNG(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k,
                                                           const RandomEngine& random_gen) noexcept
            {
                int start = start_index_arr(i,j,k);
                for (int n = start; n < start+per_cell_count_arr(i,j,k); n++) {
                    Real r[3] = {Random(random_gen), Random(random_gen), Random(random_gen)};
                    Real v[3] = {zero, zero, zero};

                    Real x = plo[0] + (i + r[0])*dx[0];
                    Real y = plo[1] + (j + r[1])*dx[1];
                    Real z = plo[2] + (k + r[2])*dx[2];

                    auto& p = aos[n];
                    p.id()  = pid + n;
                    p.cpu() = current_rank;

                    p.pos(0) = x; p.pos(1) = y; p.pos(2) = z;

                    vx_lane_ptr[n] = v[0]; vy_lane_ptr[n] = v[1]; vz_lane_ptr[n] = v[2];

                    particle_mass_ptr[n] = Real(1.0e-6);
                    T_ptr[n] = zero;
               }
            });

        } else {

            ParallelFor(tile_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                int start = start_index_arr(i,j,k);
                for (int n = start; n < start+per_cell_count_arr(i,j,k); n++) {
                    Real r[3] = {Real(0.3), Real(0.7), fourth};
                    Real v[3] = {zero, zero, zero};

                    Real x = plo[0] + (i + r[0])*dx[0];
                    Real y = plo[1] + (j + r[1])*dx[1];
                    Real z = plo[2] + (k + r[2])*dx[2];

                    auto& p = aos[n];
                    p.id()  = pid + n;
                    p.cpu() = current_rank;

                    p.pos(0) = x; p.pos(1) = y; p.pos(2) = z;

                    vx_lane_ptr[n] = v[0]; vy_lane_ptr[n] = v[1]; vz_lane_ptr[n] = v[2];

                    particle_mass_ptr[n] = Real(1.0e-6);
                    T_ptr[n] = zero;
               }
            });
        }
    }

    return;
}

