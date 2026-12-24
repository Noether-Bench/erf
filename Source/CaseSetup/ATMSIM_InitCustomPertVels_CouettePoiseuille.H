    const bool use_phys_height = is_stretched_mesh();
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);
    const Real phys_top_height  = physical_z_top(geomdata, lev);
    auto problo = geomdata.ProbLo();
    auto probhi = geomdata.ProbHi();

    Real U_0   = zero;
    Real V_0   = zero;
    Real W_0   = zero;

    ParmParse vel_input_parser("prob");

    vel_input_parser.query("U_0", U_0);
    vel_input_parser.query("V_0", V_0);
    vel_input_parser.query("W_0", W_0);

    int prob_type;
    vel_input_parser.get("prob_type", prob_type);

    AMREX_ALWAYS_ASSERT (prob_type == 1 ||
                         prob_type == 10 || prob_type == 11 ||
                         prob_type == 20 || prob_type == 21);


    Real disturb_cycles_u = amrex::Real(5.0); vel_input_parser.query("disturb_cycles_u", disturb_cycles_u);
    Real disturb_cycles_v = amrex::Real(5.0); vel_input_parser.query("disturb_cycles_v", disturb_cycles_v);

    Real disturb_amp_u = zero; vel_input_parser.query("disturb_amp_u", disturb_amp_u);
    Real disturb_amp_v = zero; vel_input_parser.query("disturb_amp_v", disturb_amp_v);

    Real attr_buffer = disturb_cycles_u * two * PI / (probhi[1] - problo[1]);
    Real bval = disturb_cycles_v * two * PI / (probhi[0] - problo[0]);

    if (prob_type == 1) {

        ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const auto *const dx       = geomdata.CellSize();
            const Real z = use_phys_height ? atmsim_prob_heights::xface_height(i,j,k,z_node_heights) - phys_base_height : (k + half_value) * dx[2];
            x_vel_disturbance(i, j, k) = U_0 * z / (phys_top_height - phys_base_height);
        });

        ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const auto *const dx       = geomdata.CellSize();
            const Real z = use_phys_height ? atmsim_prob_heights::yface_height(i,j,k,z_node_heights) - phys_base_height : (k + half_value) * dx[2];
            y_vel_disturbance(i, j, k) = V_0 * z / (phys_top_height - phys_base_height);
        });

        ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            z_vel_disturbance(i, j, k) = W_0;
        });

    } else if (prob_type == 10 || prob_type == 11) {

        ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const Real* prob_lo = geomdata.ProbLo();
            const Real* dx      = geomdata.CellSize();
            const Real z_h = use_phys_height ? atmsim_prob_heights::xface_height(i,j,k,z_node_heights) : prob_lo[2] + (k + half_value) *  dx[2];

            if (prob_type == 10) {
                x_vel_disturbance(i, j, k) = one - z_h * z_h;
            } else {
                x_vel_disturbance(i, j, k) = zero;
            }
        });

        ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const Real* prob_lo = geomdata.ProbLo();
            const Real* dx      = geomdata.CellSize();
            const Real z_h = use_phys_height ? atmsim_prob_heights::yface_height(i,j,k,z_node_heights) : prob_lo[2] + (k + half_value) *  dx[2];

            if (prob_type == 11) {
               y_vel_disturbance(i, j, k) = one - z_h * z_h;
            } else {
               y_vel_disturbance(i, j, k) = zero;
            }
        });

        ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            z_vel_disturbance(i, j, k) = zero;
        });

    } else if (prob_type == 20 || prob_type == 21) {

        ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const Real* prob_lo = geomdata.ProbLo();
            const Real* prob_hi = geomdata.ProbHi();
            const Real* dx      = geomdata.CellSize();


            const Real z = fourth*( z_node_heights(i,j  ,k) + z_node_heights(i,j  ,k+1) + z_node_heights(i,j+1,k) + z_node_heights(i,j+1,k+1) );

            Real y_h = (prob_type == 20) ? two * (j + half_value) * dx[1] / (prob_hi[1] - prob_lo[1]) - one
                                                 : two * (z - phys_base_height)  / (phys_top_height - phys_base_height) - one;

            x_vel_disturbance(i, j, k) = U_0 * (one - y_h * y_h);

            if (disturb_amp_u != zero) {
                const Real yl = (j + half_value) * dx[1];
                const Real scaling = std::cos(PI/two * y_h);
                x_vel_disturbance(i, j, k) += disturb_amp_u * scaling * std::cos(attr_buffer * yl);
            }
        });

        ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const Real* prob_lo = geomdata.ProbLo();
            const Real* prob_hi = geomdata.ProbHi();
            const Real* dx      = geomdata.CellSize();

            y_vel_disturbance(i, j, k) = zero;

            const Real z = fourth*( z_node_heights(i  ,j,k) + z_node_heights(i  ,j,k+1) + z_node_heights(i+1,j,k) + z_node_heights(i+1,j,k+1) );

            if (disturb_amp_v != zero) {
                const Real xl = (i + half_value) * dx[0];
                Real y_h = (prob_type == 20) ? two * j * dx[1] / (prob_hi[1] - prob_lo[1]) - one
                                             : two * (z - phys_base_height)  / (phys_top_height - phys_base_height) - one;
                const Real scaling = std::cos(PI/two * y_h);
                y_vel_disturbance(i, j, k) += disturb_amp_v * scaling * std::cos(bval * xl);
            }
        });

        ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            z_vel_disturbance(i, j, k) = zero;
        });
    }
