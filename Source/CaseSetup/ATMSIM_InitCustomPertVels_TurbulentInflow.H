    ParmParse vel_input_parser("prob");

    Real ref_density = one; vel_input_parser.query("ref_density", ref_density);
    Real T_0   = amrex::Real(300.0); vel_input_parser.query("T_0", T_0);

    Real A_0   = one; vel_input_parser.query("A_0", A_0);
    Real PERT_ENERGY  = amrex::Real(0.1); vel_input_parser.query("PERT_ENERGY", PERT_ENERGY);

    Real kin_energy_decay_height = -1; vel_input_parser.query("kin_energy_decay_height", kin_energy_decay_height);
    Real kin_energy_decay_order = 1; vel_input_parser.query("kin_energy_decay_order", kin_energy_decay_order);

    Real x_vel_disturb_amp = zero; vel_input_parser.query("x_vel_disturb_amp", x_vel_disturb_amp);
    Real y_vel_disturb_amp = zero; vel_input_parser.query("y_vel_disturb_amp", y_vel_disturb_amp);
    Real z_vel_disturb_amp = zero; vel_input_parser.query("z_vel_disturb_amp", z_vel_disturb_amp);
    Real temp_disturb_amp = zero; vel_input_parser.query("temp_disturb_amp", temp_disturb_amp);
    bool use_rhotheta_disturb = true; vel_input_parser.query("use_rhotheta_disturb", use_rhotheta_disturb);

    Real disturb_amp_U = zero; vel_input_parser.query("disturb_amp_U", disturb_amp_U);
    Real disturb_amp_V = zero; vel_input_parser.query("disturb_amp_V", disturb_amp_V);
    Real disturb_cycles_U = amrex::Real(5.0); vel_input_parser.query("disturb_cycles_U", disturb_cycles_U);
    Real disturb_cycles_V = amrex::Real(5.0); vel_input_parser.query("disturb_cycles_V", disturb_cycles_V);
    Real disturb_depth = amrex::Real(100.0); vel_input_parser.query("disturb_depth", disturb_depth);

    const Real prob_lo_x = geomdata.ProbLo(0);
    const Real prob_hi_x = geomdata.ProbHi(0);
    const Real prob_lo_y = geomdata.ProbLo(1);
    const Real prob_hi_y = geomdata.ProbHi(1);
    Real attr_buffer = disturb_cycles_U * two * PI / (prob_hi_y - prob_lo_y);
    Real bval = disturb_cycles_V * two * PI / (prob_hi_x - prob_lo_x);
    Real x_vel_scale = disturb_amp_U * std::exp(half_value) / disturb_depth;
    Real virt_fac = disturb_amp_V * std::exp(half_value) / disturb_depth;

    const bool terrain_enabled  = (SolverSettings::terrain_mode != TerrainKind::None);

    Real U_0 = zero; vel_input_parser.query("U_0", U_0);
    Real V_0 = zero; vel_input_parser.query("V_0", V_0);
    Real W_0 = zero; vel_input_parser.query("W_0", W_0);

    ParallelForRNG(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = terrain_enabled ? fourth*( z_node_heights(i,j  ,k) + z_node_heights(i,j  ,k+1)
                                          + z_node_heights(i,j+1,k) + z_node_heights(i,j+1,k+1) )
                                   : prob_lo[2] + (k + half_value) * dx[2];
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
            const Real yl = y - prob_lo[1];
            const Real zl = z_above_terrain / disturb_depth;
            const Real z_decay = std::exp(-half_value * zl * zl);
            x_vel_disturbance(i, j, k) += x_vel_scale * z_decay * z_above_terrain * std::cos(attr_buffer * yl);
        }
    });

  ParallelForRNG(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept {
    const Real* prob_lo = geomdata.ProbLo();
    const Real* dx = geomdata.CellSize();
    const Real x = prob_lo[0] + (i + half_value) * dx[0];
    const Real z = terrain_enabled ? fourth*( z_node_heights(i  ,j,k) + z_node_heights(i  ,j,k+1)
                                      + z_node_heights(i+1,j,k) + z_node_heights(i+1,j,k+1) )
                               : prob_lo[2] + (k + half_value) * dx[2];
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
        const Real xl = x - prob_lo[0];
        const Real zl = z_above_terrain / disturb_depth;
        const Real z_decay = std::exp(-half_value * zl * zl);
        y_vel_disturbance(i, j, k) += virt_fac * z_decay * z_above_terrain * std::cos(bval * xl);
    }
  });

  ParallelForRNG(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept {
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
