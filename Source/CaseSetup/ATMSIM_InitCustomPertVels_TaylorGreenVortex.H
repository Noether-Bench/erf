
    const bool use_phys_height = is_stretched_mesh();

    ParmParse vel_input_parser("prob");
    Real V_0   =   one; vel_input_parser.query("V_0", V_0);

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + zero) * dx[0];
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = use_phys_height ? atmsim_prob_heights::xface_height(i,j,k,z_node_heights) : prob_lo[2] + (k + half_value) * dx[2];

        x_vel_disturbance(i, j, k) = V_0 * std::sin(x) * std::cos(y) * std::cos(z);
    });

    ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real y = prob_lo[1] + (j + zero) * dx[1];
        const Real z = use_phys_height ? atmsim_prob_heights::yface_height(i,j,k,z_node_heights) : prob_lo[2] + (k + half_value) * dx[2];

        y_vel_disturbance(i, j, k) = - V_0 * std::cos(x) * std::sin(y) * std::cos(z);
    });
