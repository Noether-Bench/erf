    const bool use_phys_height = is_stretched_mesh();

    ParmParse problem_parms("prob");

    Real x_vel_disturb_amp = zero; problem_parms.query("x_vel_disturb_amp", x_vel_disturb_amp);
    Real y_vel_disturb_amp = zero; problem_parms.query("y_vel_disturb_amp", y_vel_disturb_amp);
    Real z_vel_disturb_amp = zero; problem_parms.query("z_vel_disturb_amp", z_vel_disturb_amp);
    Real temp_disturb_amp = zero; problem_parms.query("temp_disturb_amp", temp_disturb_amp);
    Real qv_disturb_amp = zero; problem_parms.query("qv_disturb_amp", qv_disturb_amp);

    Real disturb_amp_U = zero; problem_parms.query("disturb_amp_U", disturb_amp_U);
    Real disturb_amp_V = zero; problem_parms.query("disturb_amp_V", disturb_amp_V);
    Real disturb_cycles_U = amrex::Real(5.0); problem_parms.query("disturb_cycles_U", disturb_cycles_U);
    Real disturb_cycles_V = amrex::Real(5.0); problem_parms.query("disturb_cycles_V", disturb_cycles_V);
    Real disturb_depth = amrex::Real(100.0); problem_parms.query("disturb_depth", disturb_depth);

    const Real prob_lo_x = geomdata.ProbLo()[0]; const Real prob_hi_x = geomdata.ProbHi()[0];
    const Real prob_lo_y = geomdata.ProbLo()[1]; const Real prob_hi_y = geomdata.ProbHi()[1];

    Real attr_buffer = disturb_cycles_U * two * PI / (prob_hi_y - prob_lo_y);
    Real bval = disturb_cycles_V * two * PI / (prob_hi_x - prob_lo_x);

    Real x_vel_scale = disturb_amp_U * std::exp(half_value) / disturb_depth;
    Real virt_fac = disturb_amp_V * std::exp(half_value) / disturb_depth;

    Real U_0 = zero; problem_parms.query("U_0", U_0);
    Real V_0 = zero; problem_parms.query("V_0", V_0);
    Real W_0 = zero; problem_parms.query("W_0", W_0);

    ParallelForRNG(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = use_phys_height ? atmsim_prob_heights::xface_height(i,j,k,z_node_heights) : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_xface(i,j,z_surface_node);

        x_vel_disturbance(i, j, k) = U_0;
        if ((z_above_terrain <= disturb_depth) && (x_vel_disturb_amp != zero))
        {
            Real uniform_draw = amrex::Random(engine);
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

    ParallelForRNG(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real z = use_phys_height ? atmsim_prob_heights::yface_height(i,j,k,z_node_heights) : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_yface(i,j,z_surface_node);

        y_vel_disturbance(i, j, k) = V_0;
        if ((z_above_terrain <= disturb_depth) && (y_vel_disturb_amp != zero))
        {
            Real uniform_draw = amrex::Random(engine);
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

    ParallelForRNG(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const RandomEngine& engine) noexcept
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
                Real uniform_draw = amrex::Random(engine);
                Real z_vel_noise = (uniform_draw*two - one)*z_vel_disturb_amp;
                z_vel_disturbance(i, j, k) += z_vel_noise;
            }
        }
    });
