
    amrex::Gpu::streamSynchronize();
    Real U_0 = zero;
    Real V_0 = zero;

    ParmParse vel_input_parser("prob");
    vel_input_parser.query("U_0", U_0);
    vel_input_parser.query("V_0", V_0);

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        x_vel_disturbance(i, j, k) = U_0;
    });

    ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        y_vel_disturbance(i, j, k) = V_0;
    });

    const auto dx = geomdata.CellSize();
    amrex::GpuArray<Real, AMREX_SPACEDIM> dxInv;
    dxInv[0] = one / dx[0]; dxInv[1] = one / dx[1]; dxInv[2] = one / dx[2];

    if (sc.terrain_mode == TerrainKind::StaticConforming ||
        sc.terrain_mode == TerrainKind::DeformingMesh   ) {
        ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            z_vel_disturbance(i, j, k) = OmegaToWind(i, j, k, zero,
                                             x_vel_disturbance, y_vel_disturbance,
                                             map_factor_u, mf_v, z_node_heights, dxInv);
        });
    }
