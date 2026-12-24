
    ParmParse vel_input_parser("prob");

    amrex::Real center_x_frac = half_value;             vel_input_parser.query("xc", center_x_frac);
    amrex::Real center_y_frac = half_value;                         vel_input_parser.query("yc", center_y_frac);
    amrex::Real R       = two;                vel_input_parser.query("R", R);
    amrex::Real sigma   = one;                vel_input_parser.query("sigma", sigma);
    amrex::Real beta    = amrex::Real(0.01);  vel_input_parser.query("beta", beta);

    amrex::Real temp_inf   = amrex::Real(300.0); vel_input_parser.query("temp_inf", temp_inf);
    amrex::Real mach_inf   = amrex::Real(0.2);   vel_input_parser.query("mach_inf", mach_inf);
    amrex::Real alpha   = zero;               vel_input_parser.query("alpha", alpha);
    amrex::Real gamma   = Gamma;              vel_input_parser.query("gamma", gamma);

    const amrex::Real* prob_lo = geomdata.ProbLo();
    const amrex::Real* prob_hi = geomdata.ProbHi();

    amrex::Real xc = center_x_frac * (prob_hi[0] - prob_lo[0]);
    amrex::Real yc = center_y_frac * (prob_hi[1] - prob_lo[1]);

    amrex::Real sound_speed_inf = std::sqrt(gamma * R_d * temp_inf);

    ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* dx = geomdata.CellSize();

        const Real x =  i           * dx[0];
        const Real y = (j + half_value) * dx[1];
        const Real Omg = atmsim_vortex_profile(x,y,xc,yc,R,beta,sigma);

        x_vel_disturbance(i, j, k) = (mach_inf * std::cos(alpha)
                            - (y - yc)/R * Omg) * sound_speed_inf;
    });

    ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real* dx = geomdata.CellSize();

        const Real x = (i + half_value) * dx[0];
        const Real y =  j           * dx[1];
        const Real Omg = atmsim_vortex_profile(x,y,xc,yc,R,beta,sigma);

        y_vel_disturbance(i, j, k) = (mach_inf * std::sin(alpha)
                            + (x - xc)/R * Omg) * sound_speed_inf;
    });
