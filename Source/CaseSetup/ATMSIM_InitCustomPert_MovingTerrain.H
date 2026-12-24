
    ParmParse pp("prob");
    Real WaveAmplitude = zero       ; pp.query("WaveAmplitude", WaveAmplitude);
    Real terrain_wave_spacing = Real(100.); pp.queryAdd("terrain_wave_spacing", terrain_wave_spacing);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(terrain_wave_spacing > zero, "prob.terrain_wave_spacing must be > 0");

    Real g           = GRAVITY_ACCEL;
    Real kp          = two * PI / terrain_wave_spacing;
    Real omega       = std::sqrt(g * kp);
    Real H           = physical_z_top(geomdata, lev);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const auto prob_lo  = geomdata.ProbLo();
        const auto dx       = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];

        Real z = z_cc_field(i,j,k);
        Real z_base_val = WaveAmplitude * std::sin(kp * x);
        z -= z_base_val;

        Real fac     = std::cosh( kp * (z - H) ) / std::sinh(kp * H);
        Real p_prime = -(WaveAmplitude * omega * omega / kp) * fac * std::sin(kp * x) * hydrostatic_density(i,j,k);
        Real total_pressure = hydrostatic_pressure(i,j,k) + p_prime;

        state_disturbance(i, j, k, RhoPotTemp_comp) = getRhoThetaFromPressure(total_pressure) - getRhoThetaFromPressure(hydrostatic_pressure(i,j,k));

        state_disturbance(i, j, k, RhoTracer_comp) = zero;
    });
