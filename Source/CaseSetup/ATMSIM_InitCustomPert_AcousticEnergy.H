    ParmParse pp("prob");
    Real disturb_amp_p  = zero;              pp.query("disturb_amp_p" , disturb_amp_p);
    Real disturb_center_x     = half_value * (geomdata.ProbLo(0) + geomdata.ProbHi(0));
                                          pp.query("disturb_center_x"    , disturb_center_x);
    Real disturb_center_z     = Real(3000.);       pp.query("disturb_center_z"    , disturb_center_z);
    Real disturb_radius = Real(1000.);       pp.query("disturb_radius", disturb_radius);

    const bool density_is_fixed = (sc.density_pinned[lev] == 1);
    const int  vap_comp_index   = sc.humid_indices.qv;

    if (disturb_amp_p != zero) {
        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const auto prob_lo = geomdata.ProbLo();
            const auto dx      = geomdata.CellSize();

            const Real x = ( prob_lo[0] + (i + half_value) * dx[0] ) / mf_m(i,j,0);
            const Real z = (z_cc_field) ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];

            const Real r2 = ( (x-disturb_center_x)*(x-disturb_center_x) + (z-disturb_center_z)*(z-disturb_center_z) ) / (disturb_radius*disturb_radius);
            const Real dp = disturb_amp_p * std::exp(-r2);

            const Real rho      = state(i,j,k,ConsDensity_comp);
            const Real masstheta = state(i,j,k,RhoPotTemp_comp);
            const Real qv       = (vap_comp_index >= 0) ? state(i,j,k,vap_comp_index)/rho : zero;

            const Real p            = getPressureFromRhoTheta(masstheta, qv);
            const Real rho_theta_adjusted = getRhoThetaFromPressure(p + dp, qv);

            state_disturbance(i,j,k,RhoPotTemp_comp) = rho_theta_adjusted - masstheta;
            if (!density_is_fixed) {
                state_disturbance(i,j,k,ConsDensity_comp) = rho * (rho_theta_adjusted / masstheta - one);
            }
        });
    }
