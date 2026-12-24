
    amrex::Gpu::streamSynchronize();
    const Real* problo = geomdata.ProbLo();
    const Real* probhi = geomdata.ProbHi();

    ParmParse vel_input_parser("prob");
    Real U_0 = zero; vel_input_parser.query("U_0", U_0);
    Real V_0 = zero; vel_input_parser.query("V_0", V_0);
    Real x_vel_disturb_amp = zero; vel_input_parser.query("x_vel_disturb_amp", x_vel_disturb_amp);
    Real y_vel_disturb_amp = zero; vel_input_parser.query("y_vel_disturb_amp", y_vel_disturb_amp);
    Real z_vel_disturb_amp = zero; vel_input_parser.query("z_vel_disturb_amp", z_vel_disturb_amp);
    Real disturb_amp_U = zero; vel_input_parser.query("disturb_amp_U", disturb_amp_U);
    Real disturb_amp_V = zero; vel_input_parser.query("disturb_amp_V", disturb_amp_V);
    Real disturb_cycles_U  = amrex::Real(5.0); vel_input_parser.query("disturb_cycles_U", disturb_cycles_U);
    Real disturb_cycles_V  = amrex::Real(5.0); vel_input_parser.query("disturb_cycles_V", disturb_cycles_V);;
    Real disturb_depth = one; vel_input_parser.query("disturb_depth", disturb_depth);

    vel_input_parser.query("disturb_depth", disturb_depth);


    Real bval = disturb_cycles_V * two * PI / (probhi[0] - problo[0]);
    Real virt_fac = disturb_amp_V * std::exp(half_value) / disturb_depth;

    const bool terrain_enabled  = (SolverSettings::terrain_mode != TerrainKind::None);

    ParallelForRNG(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real z = terrain_enabled ? fourth*( z_node_heights(i,j  ,k) + z_node_heights(i,j  ,k+1)
                                          + z_node_heights(i,j+1,k) + z_node_heights(i,j+1,k+1) )
            : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_xface(i,j,z_surface_node);

        x_vel_disturbance(i, j, k) = zero;
        if ((z_above_terrain <= disturb_depth) && (x_vel_disturb_amp != zero))
        {
            Real uniform_draw = amrex::Random(engine);
            Real x_vel_noise = (uniform_draw*two - one)*x_vel_disturb_amp;
            x_vel_disturbance(i, j, k) += x_vel_noise;
        }
    });

    ParallelForRNG(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real z = terrain_enabled ? fourth*( z_node_heights(i  ,j,k) + z_node_heights(i  ,j,k+1)
                                          + z_node_heights(i+1,j,k) + z_node_heights(i+1,j,k+1) )
            : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_yface(i,j,z_surface_node);

        y_vel_disturbance(i, j, k) = zero;
        if ((z_above_terrain <= disturb_depth) && (y_vel_disturb_amp != zero))
        {
            Real uniform_draw = amrex::Random(engine);
            Real y_vel_noise = (uniform_draw*two - one)*y_vel_disturb_amp;
            y_vel_disturbance(i, j, k) += y_vel_noise;
        }
        if (disturb_amp_V != zero)
        {
            const Real xl = x - prob_lo[0];
            const Real zl = z_above_terrain / disturb_depth;
            const Real z_decay = std::exp(-half_value * zl * zl);
            y_vel_disturbance(i, j, k) += virt_fac * z_decay * z_above_terrain * std::cos(bval * xl);
        }
    });

    const auto dx = geomdata.CellSize();
    amrex::GpuArray<Real, AMREX_SPACEDIM> dxInv;
    dxInv[0] = one / dx[0];
    dxInv[1] = one / dx[1];
    dxInv[2] = one / dx[2];

    ParallelForRNG(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const int domain_bottom_k = geomdata.Domain().smallEnd()[2];
        const int top_index_z = geomdata.Domain().bigEnd()[2];

        if (k == domain_bottom_k || k == top_index_z+1)
        {
            z_vel_disturbance(i, j, k) = zero;
        }
        else if (z_vel_disturb_amp != zero)
        {
            Real uniform_draw = amrex::Random(engine);
            Real z_vel_noise = (uniform_draw*two - one)*z_vel_disturb_amp;
            z_vel_disturbance(i, j, k) = z_vel_noise;
        }
    });
