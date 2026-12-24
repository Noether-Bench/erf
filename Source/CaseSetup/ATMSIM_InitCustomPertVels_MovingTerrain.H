    ParmParse problem_parms("prob");
    Real WaveAmplitude = zero;        problem_parms.query("WaveAmplitude", WaveAmplitude);
    Real terrain_wave_spacing = Real(100.); problem_parms.queryAdd("terrain_wave_spacing", terrain_wave_spacing);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(terrain_wave_spacing > zero, "prob.terrain_wave_spacing must be > 0");

    Real g           = GRAVITY_ACCEL;
    Real kp          = two * PI / terrain_wave_spacing;
    Real omega       = std::sqrt(g * kp);
    Real H           = physical_z_top(geomdata, lev);

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const auto prob_lo  = geomdata.ProbLo();
        const auto dx       = geomdata.CellSize();

        const Real x = prob_lo[0] + i * dx[0];
        Real z = fourth * (z_node_heights(i,j,k) + z_node_heights(i,j+1,k) + z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1));

        Real z_base_val = WaveAmplitude * std::sin(kp * x);
        z -= z_base_val;

        Real fac     = std::cosh( kp * (z - H) ) / std::sinh(kp * H);

        x_vel_disturbance(i, j, k) = -WaveAmplitude * omega * fac * std::sin(kp * x);
    });

    ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const auto prob_lo    = geomdata.ProbLo();
        const auto dx         = geomdata.CellSize();

        Real x   = prob_lo[0] + (i + half_value) * dx[0];
        Real z   = fourth * ( z_node_heights(i,j,k) + z_node_heights(i+1,j,k) + z_node_heights(i,j+1,k) + z_node_heights(i+1,j+1,k) );
        Real z_base_val = WaveAmplitude * std::sin(kp * x);

        z -= z_base_val;
        Real fac = std::sinh( kp * (z - H) ) / std::sinh(kp * H);

        z_vel_disturbance(i, j, k) = WaveAmplitude * omega * fac * std::cos(kp * x);
    });
