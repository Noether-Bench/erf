    const bool use_phys_height = is_stretched_mesh();
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);
    const Real phys_top_height  = physical_z_top(geomdata, lev);

    ParmParse pp("prob");
    Real A_0 = one  ; pp.query("A_0", A_0);
    Real B_0 = zero  ; pp.query("B_0", B_0);
    Real radius_frac = zero; pp.query("radius_frac", radius_frac);
    Real ref_density = one; pp.query("ref_density", ref_density);

    Real center_x_frac = half_value; pp.query("center_x_frac", center_x_frac);
    Real center_y_frac = half_value; pp.query("center_y_frac", center_y_frac);
    Real z_center_frac = half_value; pp.query("z_center_frac", z_center_frac);

    int prob_type = -1;
    pp.query("prob_type", prob_type);

    Real x_semi_axis = amrex::Real(10.0); pp.query("x_semi_axis", x_semi_axis);
    Real z_semi_axis = amrex::Real(10.0); pp.query("z_semi_axis", z_semi_axis);

    if (prob_type == 11) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(x_semi_axis > zero && z_semi_axis > zero,
            "prob.x_semi_axis and prob.z_semi_axis must be > 0 for prob.prob_type = 11");
    }

    AMREX_ALWAYS_ASSERT(sc.terrain_mode == TerrainKind::EB);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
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
        const Real planar_radius_xz = std::sqrt((x-xc)*(x-xc) + (z-zc)*(z-zc));
        const Real planar_radius_xz_scaled   = std::sqrt((x-xc)*(x-xc)/x_semi_axis/x_semi_axis
                                          +(z-zc)*(z-zc)/z_semi_axis/z_semi_axis);

        if (prob_type == 10)
        {
            state_disturbance(i, j, k, RhoTracer_comp) = A_0 * std::exp(-amrex::Real(0.1)*planar_radius_xz*planar_radius_xz) + B_0*std::sin(x);

        } else if (prob_type == 11) {
            if (planar_radius_xz_scaled < one)
            {
                state_disturbance(i, j, k, RhoTracer_comp) = half_value * A_0 * (one + std::cos(PI*planar_radius_xz_scaled));
            }
        } else {
            if (r3d < r0) {
                state_disturbance(i, j, k, RhoTracer_comp) = A_0;
            }
        }

        state_disturbance(i, j, k, RhoTracer_comp) *= ref_density;
    });
