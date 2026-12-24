    ParmParse problem_parms("prob");
    Real U_0 = zero; problem_parms.query("U_0", U_0);

    const GpuArray<Real, AMREX_SPACEDIM> prob_lo = {
        geomdata.ProbLo(0), geomdata.ProbLo(1), geomdata.ProbLo(2)};
    const GpuArray<Real, AMREX_SPACEDIM> prob_hi = {
        geomdata.ProbHi(0), geomdata.ProbHi(1), geomdata.ProbHi(2)};
    const GpuArray<Real, AMREX_SPACEDIM> dx = {
        geomdata.CellSize(0), geomdata.CellSize(1), geomdata.CellSize(2)};
    const int nx = geomdata.Domain().length(0);
    const int ny = geomdata.Domain().length(1);
    const Real lx = prob_hi[0] - prob_lo[0];
    const Real ly = prob_hi[1] - prob_lo[1];
    const Real lz = prob_hi[2] - prob_lo[2];
    const auto length = GpuArray<Real, AMREX_SPACEDIM>{lx, ly, lz};
    const Real v_pert_scale = atmsim_cloud_chamber::stagger_v_factor(
        lx, ly, dx[0], dx[1], nx, ny);

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real x = prob_lo[0] + Real(i) * dx[0];
        const Real y = prob_lo[1] + (Real(j) + half_value) * dx[1];
        const Real z = prob_lo[2] + (Real(k) + half_value) * dx[2];
        x_vel_disturbance(i, j, k) = atmsim_cloud_chamber::u_vel_perturb(
            x, y, z, prob_lo, length, U_0, nx, ny);
    });

    ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real x = prob_lo[0] + (Real(i) + half_value) * dx[0];
        const Real y = prob_lo[1] + Real(j) * dx[1];
        const Real z = prob_lo[2] + (Real(k) + half_value) * dx[2];
        y_vel_disturbance(i, j, k) = atmsim_cloud_chamber::v_vel_perturb(
            x, y, z, prob_lo, length, U_0, v_pert_scale, nx, ny);
    });

    ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        z_vel_disturbance(i, j, k) = atmsim_cloud_chamber::w_vel_perturb();
    });
