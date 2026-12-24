
    auto problo = geomdata.ProbLo();
    auto probhi = geomdata.ProbHi();

    ParmParse problem_parms("prob");

    int use_hash_rng = 0;
    int seed_is_pinned = 0;
    long random_seed = -1;
    {
        ParmParse pp_atmsim("sim");
        pp_atmsim.query("use_hash_rng", use_hash_rng);
        pp_atmsim.query("seed_is_pinned", seed_is_pinned);
        pp_atmsim.query("random_seed", random_seed);
    }
    const std::uint64_t init_rng_seed = seed_is_pinned
        ? std::uint64_t(1024)
        : ((random_seed >= 0) ? static_cast<std::uint64_t>(random_seed) : std::uint64_t(0));
    constexpr int x_vel_rng_stream = 1;
    constexpr int y_vel_rng_stream = 2;
    constexpr int z_vel_rng_stream = 3;

    Real U_0 = zero; problem_parms.query("U_0", U_0);
    Real V_0 = zero; problem_parms.query("V_0", V_0);
    Real W_0 = zero; problem_parms.query("W_0", W_0);

    Real x_vel_disturb_amp = zero; problem_parms.query("x_vel_disturb_amp", x_vel_disturb_amp);
    Real y_vel_disturb_amp = zero; problem_parms.query("y_vel_disturb_amp", y_vel_disturb_amp);
    Real z_vel_disturb_amp = zero; problem_parms.query("z_vel_disturb_amp", z_vel_disturb_amp);

    Real disturb_amp_U = zero; problem_parms.query("disturb_amp_U", disturb_amp_U);
    Real disturb_amp_V = zero; problem_parms.query("disturb_amp_V", disturb_amp_V);
    Real disturb_cycles_U = amrex::Real(5.0); problem_parms.query("disturb_cycles_U", disturb_cycles_U);
    Real disturb_cycles_V = amrex::Real(5.0); problem_parms.query("disturb_cycles_V", disturb_cycles_V);
    Real disturb_depth = amrex::Real(100.0); problem_parms.query("disturb_depth", disturb_depth);

    Real attr_buffer = disturb_cycles_U * two * PI / (probhi[1] - problo[1]);
    Real bval = disturb_cycles_V * two * PI / (probhi[0] - problo[0]);
    Real x_vel_scale = disturb_amp_U * std::exp(half_value) / disturb_depth;
    Real virt_fac = disturb_amp_V * std::exp(half_value) / disturb_depth;

    if (disturb_depth > 0) {
        if ((disturb_amp_U != zero) || (disturb_amp_V != zero)) {
            amrex::Print() << "Adding divergence-free perturbations "
                           << disturb_amp_U << " " << disturb_amp_V
                           << std::endl;
        }
        if (x_vel_disturb_amp != zero) {
            amrex::Print() << "Adding random x-velocity perturbations" << std::endl;
        }
        if (y_vel_disturb_amp != zero) {
            amrex::Print() << "Adding random y-velocity perturbations" << std::endl;
        }
    }

    ParallelForRNG(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = (z_node_heights) ? fourth*( z_node_heights(i,j  ,k) + z_node_heights(i,j  ,k+1)
                                     + z_node_heights(i,j+1,k) + z_node_heights(i,j+1,k+1) )
                                   : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_xface(i,j,z_surface_node);

        x_vel_disturbance(i, j, k) = U_0;
        if ((z_above_terrain <= disturb_depth) && (x_vel_disturb_amp != zero))
        {
            Real uniform_draw;
            if (use_hash_rng) {
                uniform_draw = atmsim_hash_rng::hash_unit_interval(
                    i, j, k, x_vel_rng_stream, lev, init_rng_seed);
            } else {
                uniform_draw = amrex::Random(engine);
            }
            Real x_vel_noise = (uniform_draw*two - one)*x_vel_disturb_amp;
            x_vel_disturbance(i, j, k) += x_vel_noise;
        }
        if (disturb_amp_U != zero)
        {
            const amrex::Real yl = y - prob_lo[1];
            const amrex::Real zl = z_above_terrain / disturb_depth;
            const amrex::Real z_decay = std::exp(-half_value * zl * zl);
            x_vel_disturbance(i, j, k) += x_vel_scale * z_decay * z_above_terrain * std::cos(attr_buffer * yl);
        }
    });

    ParallelForRNG(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real z = (z_node_heights) ? fourth*( z_node_heights(i  ,j,k) + z_node_heights(i  ,j,k+1)
                                     + z_node_heights(i+1,j,k) + z_node_heights(i+1,j,k+1) )
                                   : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_yface(i,j,z_surface_node);

        y_vel_disturbance(i, j, k) = V_0;
        if ((z_above_terrain <= disturb_depth) && (y_vel_disturb_amp != zero))
        {
            Real uniform_draw;
            if (use_hash_rng) {
                uniform_draw = atmsim_hash_rng::hash_unit_interval(
                    i, j, k, y_vel_rng_stream, lev, init_rng_seed);
            } else {
                uniform_draw = amrex::Random(engine);
            }
            Real y_vel_noise = (uniform_draw*two - one)*y_vel_disturb_amp;
            y_vel_disturbance(i, j, k) += y_vel_noise;
        }
        if (disturb_amp_V != zero)
        {
            const amrex::Real xl = x - prob_lo[0];
            const amrex::Real zl = z_above_terrain / disturb_depth;
            const amrex::Real z_decay = std::exp(-half_value * zl * zl);
            y_vel_disturbance(i, j, k) += virt_fac * z_decay * z_above_terrain * std::cos(bval * xl);
        }
    });

    ParallelForRNG(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const int domain_bottom_k = geomdata.Domain().smallEnd()[2];
        const int top_index_z = geomdata.Domain().bigEnd()[2];

        if (k == domain_bottom_k || k == top_index_z+1)
        {
            z_vel_disturbance(i, j, k) = zero;
        }
        else
        {
            z_vel_disturbance(i, j, k) = W_0;
            if (z_vel_disturb_amp != zero)
            {
                Real uniform_draw;
                if (use_hash_rng) {
                    uniform_draw = atmsim_hash_rng::hash_unit_interval(
                        i, j, k, z_vel_rng_stream, lev, init_rng_seed);
                } else {
                    uniform_draw = amrex::Random(engine);
                }
                Real z_vel_noise = (uniform_draw*two - one)*z_vel_disturb_amp;
                z_vel_disturbance(i, j, k) += z_vel_noise;
            }
        }
    });
