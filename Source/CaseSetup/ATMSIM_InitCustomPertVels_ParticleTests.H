  ParmParse vel_input_parser("prob");
  Real U_0 = zero; vel_input_parser.query("U_0",U_0);

  const Real ztop_val = physical_z_top(geomdata, lev);

  ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
  {
      Real z_bottom = z_surface_node(i,j,0);
      x_vel_disturbance(i, j, k) = U_0 * ztop_val / (ztop_val - z_bottom);
  });

  const auto dx = geomdata.CellSize();
  amrex::GpuArray<Real, AMREX_SPACEDIM> dxInv;
  dxInv[0] = one / dx[0];
  dxInv[1] = one / dx[1];
  dxInv[2] = one / dx[2];

  ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
  {
      z_vel_disturbance(i, j, k) = OmegaToWind(i, j, k, zero,
                                       x_vel_disturbance, y_vel_disturbance,
                                       map_factor_u, mf_v, z_node_heights, dxInv);
  });
