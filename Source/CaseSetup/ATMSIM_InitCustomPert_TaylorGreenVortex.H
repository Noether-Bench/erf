
    const bool use_phys_height = is_stretched_mesh();

    ParmParse pp("prob");
    Real ref_density =   one; pp.query("ref_density", ref_density);
    Real   T_0 = amrex::Real(300.0); pp.query("T_0", T_0);
    Real M_0   =   one; pp.query("M_0", M_0);
    Real V_0   =   one; pp.query("V_0", V_0);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];

        const Real p = ref_density * V_0*V_0*
                              ( one / (Gamma * M_0 * M_0)
                              + (one / amrex::Real(16.0)) * (std::cos(2 * x) + std::cos(2 * y)) * (std::cos(2 * z) + 2));
        state_disturbance(i, j, k, RhoPotTemp_comp) = getRhoThetaFromPressure(p) - getRhoThetaFromPressure(hydrostatic_pressure(i,j,k));

        state_disturbance(i, j, k, RhoTracer_comp) = one * ref_density;
    });
