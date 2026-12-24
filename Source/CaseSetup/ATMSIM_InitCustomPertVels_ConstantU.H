
    ParmParse problem_parms("prob");
    Real W_0 = zero; problem_parms.query("W_0", W_0);
    Real U_0 = zero; problem_parms.query("U_0", U_0);
    Real V_0 = zero; problem_parms.query("V_0", V_0);

    ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        z_vel_disturbance(i, j, k) = W_0;
    });

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        x_vel_disturbance(i, j, k) = U_0;
    });

    ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        y_vel_disturbance(i, j, k) = V_0;
    });
