
    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real z_cc_field = amrex::Real(0.125) * (
          z_node_heights(i,j,k  ) + z_node_heights(i+1,j,k  ) + z_node_heights(i,j+1,k  ) + z_node_heights(i+1,j+1,k  ) +
          z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j+1,k+1) );

        x_vel_disturbance(i,j,k) = -amrex::Real(12.0)*std::max(amrex::Real(0), (amrex::Real(2.5e3) - z_cc_field)/amrex::Real(2.5e3));
    });

