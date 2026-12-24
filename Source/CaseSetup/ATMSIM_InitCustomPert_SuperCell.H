
    const bool use_phys_height = is_stretched_mesh();

    const bool moisture_active = (sc.moist_physics_kind != MoistureScheme::None);

    const int khi = geomdata.Domain().bigEnd()[2];

    AMREX_ALWAYS_ASSERT(bx.smallEnd(2) >= 0 && bx.bigEnd(2) <= khi);

    ParmParse problem_parms("prob");
    Real q_t = amrex::Real(0.02);
    problem_parms.query("total_water_init",q_t);

    Real equiv_theta = amrex::Real(320.0);
    problem_parms.query("equiv_theta",equiv_theta);

    bool use_fitted_sat = false;
    problem_parms.query("use_empirical_psat",use_fitted_sat);
    const SaturationFormula saturation_formula = use_fitted_sat ? SaturationFormula::FitCurve : SolverSettings::saturation_scheme;

    const amrex::Real& dz        = geomdata.CellSize()[2];


    Vector<Real> h_r(khi+2);
    Vector<Real> h_p(khi+2);
    Vector<Real> h_t(khi+2);
    Vector<Real> host_vapor(khi+2);

    amrex::Gpu::DeviceVector<Real> d_r(khi+2);
    amrex::Gpu::DeviceVector<Real> d_p(khi+2);
    amrex::Gpu::DeviceVector<Real> d_t(khi+2);
    amrex::Gpu::DeviceVector<Real> dev_vapor(khi+2);

    Real height =  amrex::Real(1200.);
    problem_parms.query("height",height);

    Real   tropopause_height = amrex::Real(12000.);
    problem_parms.query("tropopause_height",tropopause_height);

    Real x_c  = zero  ; problem_parms.query("x_c", x_c);
    Real y_c  = zero  ; problem_parms.query("y_c", y_c);
    Real z_c  = amrex::Real(1.5e3); problem_parms.query("z_c", z_c);

    Real r_c = one;

    Real x_r  = amrex::Real(10.0e3); problem_parms.query("x_r", x_r);
    Real y_r  = amrex::Real(10.0e3); problem_parms.query("y_r", y_r);
    Real z_r  = amrex::Real(1.5e3); problem_parms.query("z_r", z_r);

    Real tropopause_temp     = amrex::Real(213.0); problem_parms.query("tropopause_temp", tropopause_temp);
    Real tropopause_theta = amrex::Real(343.0); problem_parms.query("tropopause_theta",tropopause_theta);
    Real bubble_theta_amp  =   three; problem_parms.query("bubble_theta_amp", bubble_theta_amp);
    Real theta_init_val  = amrex::Real(300.0); problem_parms.query("theta_init_val",theta_init_val);

    if (use_phys_height) {
        HydrostaticUtils::build_hse_flat(h_t.data(), h_r.data(),h_p.data(),host_vapor.data(),physical_z_levels[lev].data(),khi,
                                                 q_t,equiv_theta,saturation_formula,sc.gravity,true,height,tropopause_height,
                                                 theta_init_val, tropopause_theta, tropopause_temp);
    } else {
        HydrostaticUtils::build_hse_flat(h_t.data(), h_r.data(),h_p.data(),host_vapor.data(),dz,geomdata.ProbLo(2),khi,
                                                 q_t,equiv_theta,saturation_formula,sc.gravity,true,height,tropopause_height,
                                                 theta_init_val, tropopause_theta, tropopause_temp);
    }

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_r.begin(), h_r.end(), d_r.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_p.begin(), h_p.end(), d_p.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_t.begin(), h_t.end(), d_t.begin());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, host_vapor.begin(), host_vapor.end(), dev_vapor.begin());

    Real* t   = d_t.data();
    Real* p   = d_p.data();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const auto prob_lo  = geomdata.ProbLo();
        const auto dx       = geomdata.CellSize();
        const Real x        = prob_lo[0] + (i + half_value) * dx[0];
        const Real y        = prob_lo[1] + (j + half_value) * dx[1];
        const Real z        = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain    = z - atmsim_prob_heights::surface_height_cc(i,j,z_surface_node);
        Real rad, pot_temp_change, pot_temp_total, temperature, rho, RH, scalar;

        rad = std::sqrt( amrex::Math::powi<2>((x - x_c)/x_r) +
                         amrex::Math::powi<2>((y - y_c)/y_r) +
                         amrex::Math::powi<2>((z - z_c)/z_r) );

        if(rad <= r_c) {
            pot_temp_change = bubble_theta_amp * amrex::Math::powi<2>(std::cos(PI*rad/two));
            scalar = amrex::Math::powi<2>(std::cos(PI*rad/two));
        } else {
            pot_temp_change = zero;
            scalar = zero;
        }

        Real norm_height = z_above_terrain / tropopause_height;
        int zone_id = -1;
        if (z_above_terrain <= height) {
            zone_id = 1;
        } else if (z_above_terrain <= tropopause_height) {
            zone_id = 2;
        } else {
            zone_id = 3;
        }

        pot_temp_total     = t[k] + pot_temp_change;
        temperature     = getTempFromPressureTheta(p[k], pot_temp_total, dry_r_over_spheat);
        Real T_b        = getTempFromPressureTheta(p[k], t[k]       , dry_r_over_spheat);
        RH              = HydrostaticUtils::constant_relative_humidity(p[k], T_b, saturation_formula, zone_id, norm_height);

        Real vapor_hot;
        if (z_above_terrain < height) {
            vapor_hot = amrex::Real(0.014);
        } else {
            vapor_hot = HydrostaticUtils::mixing_ratio_from_rh(p[k], T_b, RH, saturation_formula, zone_id);
        }

        rho = p[k]/(R_d*temperature*(one + vapor_over_dry_r*vapor_hot));

        Real background_temp = getTempFromPressureTheta(p[k], t[k], dry_r_over_spheat);
        Real temp_ambient           = getTempFromPressureTheta(p[k], t[k], dry_r_over_spheat);
        Real background_rel_humidity          = HydrostaticUtils::constant_relative_humidity(p[k], temp_ambient, saturation_formula, zone_id, norm_height);

        Real vapor_ambient;
        if (z_above_terrain < height) {
            vapor_ambient = amrex::Real(0.014);
        } else {
            vapor_ambient = HydrostaticUtils::mixing_ratio_from_rh(p[k], temp_ambient, background_rel_humidity, saturation_formula, zone_id);
        }

        Real rho_ambient         = getRhoFromTempPressure(background_temp, p[k], vapor_ambient);

        state_disturbance(i, j, k, RhoPotTemp_comp) = rho*pot_temp_total - rho_ambient*t[k]*(one + vapor_over_dry_r*vapor_ambient);
        state_disturbance(i, j, k, ConsDensity_comp)      = rho - rho_ambient*(one + vapor_ambient);

        state_disturbance(i, j, k, RhoTracer_comp) = rho*scalar;

        if (moisture_active) {
            state_disturbance(i, j, k, RhoMoist1_comp) = rho*vapor_hot;
            state_disturbance(i, j, k, RhoMoist2_comp) = zero;
        }

    });

    Gpu::streamSynchronize();
