
    const bool use_phys_height = is_stretched_mesh();

    amrex::Gpu::streamSynchronize();
    ParmParse vel_input_parser("prob");
    Real V_0   = zero;  vel_input_parser.query("V_0", V_0);
    Real W_0   = zero;  vel_input_parser.query("W_0", W_0);

    Real U_0   = zero;  vel_input_parser.query("U_0", U_0);
    Real z0    = amrex::Real(0.1);  vel_input_parser.query("z0", z0);
    Real log_ref_height  = amrex::Real(80.0); vel_input_parser.query("log_ref_height", log_ref_height);
    Real log_ref_speed  = zero;  vel_input_parser.query("log_ref_speed", log_ref_speed);

    int prob_type = -1; vel_input_parser.query("prob_type", prob_type);

    Real analytic_flow_amp = zero; vel_input_parser.query("test_flow_amp", analytic_flow_amp);
    const Real flow_xlo = geomdata.ProbLo()[0], flow_ylo = geomdata.ProbLo()[1];
    const Real flow_len_x  = geomdata.ProbHi()[0] - flow_xlo;
    const Real flow_len_y  = geomdata.ProbHi()[1] - flow_ylo;
    const Real flow_zlo = geomdata.ProbLo()[2];
    const Real flow_len_z   = geomdata.ProbHi()[2] - flow_zlo;
    const Real flow_wavenum_x  = Real(2.0) * PI / flow_len_x;
    const Real flow_wavenum_y  = Real(2.0) * PI / flow_len_y;
    const Real flow_wavenum_z  = PI / flow_len_z;

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real*      dx = geomdata.CellSize();
        const Real        z = use_phys_height ? atmsim_prob_heights::xface_height(i,j,k,z_node_heights) : prob_lo[2] + (k + half_value) * dx[2];

        if (log_ref_speed != zero) {
            x_vel_disturbance(i, j, k) = U_0 + log_ref_speed *
                                  std::log((z + z0)/z0) / std::log((log_ref_height +z0)/z0);
        } else {
            x_vel_disturbance(i, j, k) = U_0;
        }
        if (analytic_flow_amp != zero) {
            const Real x = prob_lo[0] + i * dx[0];
            const Real y = prob_lo[1] + (j + half_value) * dx[1];
            x_vel_disturbance(i, j, k) += analytic_flow_amp * (flow_wavenum_z / flow_wavenum_x) * std::sin(flow_wavenum_x * (x - flow_xlo))
                                                              * std::cos(flow_wavenum_z * (z - flow_zlo))
                                 + analytic_flow_amp * std::sin(flow_wavenum_y * (y - flow_ylo));
        }
    });

    ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        y_vel_disturbance(i, j, k) = V_0;
        if (analytic_flow_amp != zero) {
            const Real* prob_lo = geomdata.ProbLo();
            const Real*      dx = geomdata.CellSize();
            const Real x = prob_lo[0] + (i + half_value) * dx[0];
            y_vel_disturbance(i, j, k) += analytic_flow_amp * std::sin(flow_wavenum_x * (x - flow_xlo));
        }
    });

    ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        z_vel_disturbance(i, j, k) = W_0;
        if (analytic_flow_amp != zero) {
            const Real* prob_lo = geomdata.ProbLo();
            const Real*      dx = geomdata.CellSize();
            const Real x = prob_lo[0] + (i + half_value) * dx[0];
            const Real z = use_phys_height ? atmsim_prob_heights::zface_height(i,j,k,z_node_heights) : prob_lo[2] + k * dx[2];
            z_vel_disturbance(i, j, k) -= analytic_flow_amp * std::cos(flow_wavenum_x * (x - flow_xlo)) * std::sin(flow_wavenum_z * (z - flow_zlo));
        }
    });
