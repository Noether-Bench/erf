    const bool use_phys_height = is_stretched_mesh();

    ParmParse problem_parms("prob");

    Real T_0 = amrex::Real(300.0); problem_parms.query("T_0", T_0);
    Real x_c = zero; problem_parms.query("x_c", x_c);
    Real x_r = zero; problem_parms.query("x_r", x_r);
    Real y_c = zero; problem_parms.query("y_c", y_c);
    Real y_r = zero; problem_parms.query("y_r", y_r);
    Real z_c = zero; problem_parms.query("z_c", z_c);
    Real z_r = zero; problem_parms.query("z_r", z_r);

    Real bubble_temp_amp = -amrex::Real(15.0); problem_parms.query("bubble_temp_amp", bubble_temp_amp);

    bool offset_is_air_temp = true; problem_parms.query("offset_is_air_temp", offset_is_air_temp);
    bool use_rho_disturb = true; problem_parms.query("use_rho_disturb", use_rho_disturb);

    bool use_moist_bubble = false; problem_parms.query("use_moist_bubble", use_moist_bubble);
    use_moist_bubble &= (sc.moist_physics_kind != MoistureScheme::None);

    Real bubble_theta_peak  = two; problem_parms.query("bubble_theta_peak", bubble_theta_peak);

    const int khi = geomdata.Domain().bigEnd()[2];

    AMREX_ALWAYS_ASSERT(bx.smallEnd(2) >= 0 && bx.bigEnd(2) <= khi);

    const Real dz        = geomdata.CellSize()[2];
    const Real rdOverCp     = sc.rdOverCp;

    amrex::Print() << "RisingBlob delta T = " << bubble_temp_amp << " K" << std::endl;
    amrex::Print() << "  centered at ("
                   << x_c << " " << y_c << " " << z_c << ")" << std::endl;
    amrex::Print() << "  with extent ("
                   << x_r << " " << y_r << " " << z_r << ")" << std::endl;

    if (T_0 <= 0)
    {
        amrex::Print() << "Ignoring T_0 = " << T_0
                       << ", background fields should have been initialized with sim.startup_mode"
                       << std::endl;
    }

    Real total_water_init = amrex::Real(0.02); problem_parms.query("total_water_init", total_water_init);

    Real equiv_theta = amrex::Real(320.0); problem_parms.query("equiv_theta",equiv_theta);

    bool use_fitted_sat = false;
    problem_parms.query("use_empirical_psat",use_fitted_sat);
    const SaturationFormula saturation_formula = use_fitted_sat ? SaturationFormula::FitCurve : SolverSettings::saturation_scheme;

    if (use_moist_bubble) {
        Vector<Real> h_r(khi+2);
        Vector<Real> h_p(khi+2);
        Vector<Real> h_t(khi+2);
        Vector<Real> host_vapor(khi+2);

        Gpu::DeviceVector<Real> d_r(khi+2);
        Gpu::DeviceVector<Real> d_p(khi+2);
        Gpu::DeviceVector<Real> d_t(khi+2);
        Gpu::DeviceVector<Real> dev_vapor(khi+2);

        if (use_phys_height) {
            HydrostaticUtils::build_hse_flat(h_t.data(), h_r.data(),h_p.data(),host_vapor.data(),physical_z_levels[lev].data(),khi,
                                                     total_water_init,equiv_theta,saturation_formula,sc.gravity,false);
        } else {
            HydrostaticUtils::build_hse_flat(h_t.data(), h_r.data(),h_p.data(),host_vapor.data(),dz,geomdata.ProbLo(2),khi,
                                                     total_water_init,equiv_theta,saturation_formula,sc.gravity,false);
        }

        Gpu::copyAsync(Gpu::hostToDevice, h_r.begin(), h_r.end(), d_r.begin());
        Gpu::copyAsync(Gpu::hostToDevice, h_p.begin(), h_p.end(), d_p.begin());
        Gpu::copyAsync(Gpu::hostToDevice, h_t.begin(), h_t.end(), d_t.begin());
        Gpu::copyAsync(Gpu::hostToDevice, host_vapor.begin(), host_vapor.end(), dev_vapor.begin());

        Real* pot_temp_ambient   = d_t.data();
        Real* pres_ambient   = d_p.data();
        Real* vapor_ambient = dev_vapor.data();

        const int  cloud_ice_index = sc.humid_indices.qi;
        const bool is_euler_model = (Microphysics::moistureModelClass(sc.moist_physics_kind)
                                  == MicroFrameType::GridBased);
        const bool partition_condensate = (cloud_ice_index >= 0) && is_euler_model;

        ParallelFor(bx, [=,zero_dev=zero,one_dev=one,liq_frac_t_min=t_cloud_lo,liq_slope=inv_cloud_span]
                    AMREX_GPU_DEVICE(int i, int j, int k)
        {
            const auto prob_lo  = geomdata.ProbLo();
            const auto dx       = geomdata.CellSize();
            const Real x        = prob_lo[0] + (i + half_value) * dx[0];
            const Real y        = prob_lo[1] + (j + half_value) * dx[1];
            const Real z        = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];

            Real rad, pot_temp_change, pot_temp_total, rho, RH;

            rad = zero_dev;
            if (x_r > 0) rad += amrex::Math::powi<2>((x - x_c)/x_r);
            if (y_r > 0) rad += amrex::Math::powi<2>((y - y_c)/y_r);
            if (z_r > 0) rad += amrex::Math::powi<2>((z - z_c)/z_r);
            rad = std::sqrt(rad);

            if (rad <= amrex::Real(1)) {
                pot_temp_change = bubble_theta_peak*amrex::Math::powi<2>(std::cos(PI*rad/two));
            } else {
                 pot_temp_change = zero_dev;
            }

            pot_temp_total  = pot_temp_ambient[k]*(pot_temp_change/amrex::Real(300.0) + 1);
            Real T = getTempFromPressureTheta(pres_ambient[k], pot_temp_total, dry_r_over_spheat);
            rho    = pres_ambient[k]/(R_d*T*(one_dev + vapor_over_dry_r*vapor_ambient[k]));
            RH     = constant_relative_humidity(saturation_formula);
            Real vapor_hot = mixing_ratio_from_rh(pres_ambient[k], T, RH, saturation_formula);

            Real temp_ambient   = getTempFromPressureTheta(pres_ambient[k], pot_temp_ambient[k], dry_r_over_spheat);
            Real rho_ambient = pres_ambient[k]/(R_d*temp_ambient*(one_dev + vapor_over_dry_r*vapor_ambient[k]));

            state_disturbance(i, j, k, RhoPotTemp_comp) = rho*pot_temp_total - rho_ambient*pot_temp_ambient[k]*(one_dev + vapor_over_dry_r*vapor_ambient[k]);
            state_disturbance(i, j, k, ConsDensity_comp)      = rho - rho_ambient*(one_dev + total_water_init);

            state_disturbance(i, j, k, RhoTracer_comp) = zero_dev;

            state_disturbance(i, j, k, RhoMoist1_comp) = rho*vapor_hot;
            state_disturbance(i, j, k, RhoMoist2_comp) = rho*(total_water_init - vapor_hot);

            if (partition_condensate) {
                Real omn = std::max(zero_dev,std::min(one_dev,(T-liq_frac_t_min)*liq_slope));
                Real qn  = state_disturbance(i, j, k, RhoMoist2_comp);
                state_disturbance(i, j, k, RhoMoist2_comp) = qn * omn;
                state_disturbance(i, j, k, cloud_ice_index)   = qn * (one_dev - omn);
            }
        });

        Gpu::streamSynchronize();
    } else {
        ParallelFor(bx, [=,zero_dev=zero] AMREX_GPU_DEVICE(int i, int j, int k)
        {
            const auto prob_lo         = geomdata.ProbLo();
            const auto dx              = geomdata.CellSize();

            const Real x = prob_lo[0] + (i + half_value) * dx[0];
            const Real y = prob_lo[1] + (j + half_value) * dx[1];
            const Real z = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];


            Real L = zero_dev;
            if (x_r > 0) L += amrex::Math::powi<2>((x - x_c)/x_r);
            if (y_r > 0) L += amrex::Math::powi<2>((y - y_c)/y_r);
            if (z_r > 0) L += amrex::Math::powi<2>((z - z_c)/z_r);
            L = std::sqrt(L);
            Real dT;
            if (L > amrex::Real(1)) {
                dT = zero_dev;
            } else {
                dT = bubble_temp_amp * amrex::Math::powi<2>(std::cos(PI*L/two));
            }

            const Real temp_hse = hydrostatic_pressure(i,j,k) / (R_d * hydrostatic_density(i,j,k));

            Real pot_temp_perturbed;
            if (offset_is_air_temp) {
                pot_temp_perturbed = (temp_hse + dT)*std::pow(p_0/hydrostatic_pressure(i,j,k), rdOverCp);
            } else {
                pot_temp_perturbed = temp_hse*std::pow(p_0/hydrostatic_pressure(i,j,k), rdOverCp) + dT;
            }

            if (use_rho_disturb)
            {
                state_disturbance(i,j,k,ConsDensity_comp)      = getRhoThetaFromPressure(hydrostatic_pressure(i,j,k)) / pot_temp_perturbed - hydrostatic_density(i,j,k);
                state_disturbance(i,j,k,RhoPotTemp_comp) = zero_dev;
            }
            else
            {
                state_disturbance(i,j,k,ConsDensity_comp)      = zero_dev;
                state_disturbance(i,j,k,RhoPotTemp_comp) = hydrostatic_density(i,j,k) * pot_temp_perturbed - getRhoThetaFromPressure(hydrostatic_pressure(i,j,k));
            }
        });
    }
