
    amrex::Gpu::streamSynchronize();
    Real U_0 = zero;
    Real V_0 = zero;

    ParmParse vel_input_parser("prob");
    vel_input_parser.query("U_0", U_0);
    vel_input_parser.query("V_0", V_0);

    Real gauss_u_peak  = zero;               vel_input_parser.query("gauss_u_peak" , gauss_u_peak);
    Real disturb_center_x     = half_value * (geomdata.ProbLo(0) + geomdata.ProbHi(0));
                                           vel_input_parser.query("disturb_center_x"    , disturb_center_x);
    Real disturb_center_z     = amrex::Real(3000.); vel_input_parser.query("disturb_center_z"    , disturb_center_z);
    Real disturb_radius = amrex::Real(1000.); vel_input_parser.query("disturb_radius", disturb_radius);

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real du = zero;
        if (gauss_u_peak != zero) {
            const auto prob_lo = geomdata.ProbLo();
            const auto dx      = geomdata.CellSize();
            const Real x = ( prob_lo[0] + i * dx[0] ) / map_factor_u(i,j,0);
            const Real z = (z_node_heights) ? fourth * ( z_node_heights(i,j,k  ) + z_node_heights(i,j+1,k  )
                                             + z_node_heights(i,j,k+1) + z_node_heights(i,j+1,k+1) )
                                  : prob_lo[2] + (k + half_value) * dx[2];
            const Real r2 = ( (x-disturb_center_x)*(x-disturb_center_x) + (z-disturb_center_z)*(z-disturb_center_z) ) / (disturb_radius*disturb_radius);
            du = gauss_u_peak * std::exp(-r2);
        }
        x_vel_disturbance(i, j, k) = U_0 + du;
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
