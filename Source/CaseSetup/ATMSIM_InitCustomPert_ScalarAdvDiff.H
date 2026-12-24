
    const bool use_phys_height = is_stretched_mesh();
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);
    const Real phys_top_height  = physical_z_top(geomdata, lev);

    ParmParse pp("prob");
    Real ref_density = one;  pp.query("ref_density", ref_density);
    Real A_0   = one;  pp.query("A_0", A_0);
    Real B_0   = zero;  pp.query("B_0", B_0);
    Real radius_frac = zero;  pp.query("radius_frac", radius_frac);

    Real center_x_frac = half_value; pp.query("center_x_frac", center_x_frac);
    Real center_y_frac = half_value; pp.query("center_y_frac", center_y_frac);
    Real z_center_frac = half_value; pp.query("z_center_frac", z_center_frac);

    int prob_type = -1; pp.query("prob_type", prob_type);

    Real theta_amp = zero; pp.query("theta_amp", theta_amp);

    if (prob_type == 11 || prob_type == 12 || prob_type == 13) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(radius_frac > zero,
            "prob.radius_frac must be > 0 for prob.prob_type = 11, 12 and 13");
    }
    ParallelFor(bx, [=,one_dev=one] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* prob_hi = geomdata.ProbHi();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];

        const Real xc = prob_lo[0] + center_x_frac * (prob_hi[0] - prob_lo[0]);
        const Real yc = prob_lo[1] + center_y_frac * (prob_hi[1] - prob_lo[1]);
        const Real zc = phys_base_height  + z_center_frac * (phys_top_height  - phys_base_height);

        const Real r0   = radius_frac * (prob_hi[0] - prob_lo[0]);

        const Real r3d    = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc) + (z-zc)*(z-zc));
        const Real planar_radius_xy = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc));
        const Real planar_radius_xz = std::sqrt((x-xc)*(x-xc) + (z-zc)*(z-zc));

        if (prob_type == 10)
        {
            state_disturbance(i, j, k, RhoTracer_comp) = A_0 * std::exp(-amrex::Real(10.)*r3d*r3d) + B_0*std::sin(x);

        } else if (prob_type == 11) {
            state_disturbance(i, j, k, RhoTracer_comp) = A_0 * fourth * (one_dev + std::cos(PI * std::min(planar_radius_xy, r0) / r0));
        } else if (prob_type == 12) {
            state_disturbance(i, j, k, RhoTracer_comp) = A_0 * fourth * (one_dev + std::cos(PI * std::min(planar_radius_xz, r0) / r0));
        } else if (prob_type == 13) {
            const Real radius_z_extent = radius_frac * (phys_top_height - phys_base_height);
            const Real planar_radius_xz_ellipse = std::sqrt((x-xc)*(x-xc)/(r0*r0) + (z-zc)*(z-zc)/(radius_z_extent*radius_z_extent));
            state_disturbance(i, j, k, RhoTracer_comp) = A_0 * fourth * (one_dev + std::cos(PI * std::min(planar_radius_xz_ellipse, one_dev)));
        } else if (prob_type == 14) {
            state_disturbance(i, j, k, RhoTracer_comp) = std::cos(PI*x);
        } else {
            if (r3d < r0) {
               state_disturbance(i, j, k, RhoTracer_comp) = A_0;
            } else {
               state_disturbance(i, j, k, RhoTracer_comp) = zero;
            }
        }

        state_disturbance(i, j, k, RhoTracer_comp) *= ref_density;
        state_disturbance(i, j, k, RhoPotTemp_comp)  += theta_amp * state_disturbance(i, j, k, RhoTracer_comp);
  });
