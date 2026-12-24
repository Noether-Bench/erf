
    ParmParse pp("prob");

    amrex::Real center_x_frac = half_value; pp.query("xc", center_x_frac);
    amrex::Real center_y_frac = half_value; pp.query("yc", center_y_frac);
    amrex::Real R = two;       pp.query("R", R);
    amrex::Real sigma = one;   pp.query("sigma", sigma);
    amrex::Real beta = amrex::Real(0.01);   pp.query("beta", beta);

    amrex::Real far_field_pressure = p_0;   pp.query("far_field_pressure", far_field_pressure);
    amrex::Real temp_inf = amrex::Real(300.0); pp.query("temp_inf", temp_inf);
    amrex::Real mach_inf = amrex::Real(0.2);   pp.query("mach_inf", mach_inf);
    amrex::Real alpha = zero;   pp.query("alpha", alpha);
    amrex::Real gamma = Gamma; pp.query("gamma", gamma);

    const amrex::Real* prob_lo = geomdata.ProbLo();
    const amrex::Real* prob_hi = geomdata.ProbHi();

    amrex::Real xc = center_x_frac * (prob_hi[0] - prob_lo[0]);
    amrex::Real yc = center_y_frac * (prob_hi[1] - prob_lo[1]);


    amrex::Real inv_gamma_excess = one / (gamma - one);


    amrex::Real ref_density = far_field_pressure / (R_d * temp_inf);

    amrex::Real sound_speed_inf = std::sqrt(gamma * R_d * temp_inf);


    const amrex::Real rdOverCp = sc.rdOverCp;

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* dx = geomdata.CellSize();

        const Real x = (i + half_value) * dx[0];
        const Real y = (j + half_value) * dx[1];

        const Real Omg = atmsim_vortex_profile(x,y,xc,yc,R,beta,sigma);
        const Real temp_rel_change = -(gamma - one)/(two*sigma*sigma) * Omg*Omg;

        const Real rho_isen_norm = std::pow(one + temp_rel_change, inv_gamma_excess);
        state_disturbance(i, j, k, ConsDensity_comp) = rho_isen_norm * ref_density - hydrostatic_density(i,j,k);

        const Real T = (one + temp_rel_change) * temp_inf;
        const Real p = std::pow(rho_isen_norm, gamma) / gamma
                              * ref_density*sound_speed_inf*sound_speed_inf;
        const Real dens_potential = ref_density * rho_isen_norm * (T * std::pow(p_0 / p, rdOverCp));
        state_disturbance(i, j, k, RhoPotTemp_comp) = dens_potential - getRhoThetaFromPressure(hydrostatic_pressure(i,j,k));

        const Real planar_radius_xy = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc));
        state_disturbance(i, j, k, RhoTracer_comp) = fourth * (one + std::cos(PI * std::min(planar_radius_xy, R) / R));
    });
