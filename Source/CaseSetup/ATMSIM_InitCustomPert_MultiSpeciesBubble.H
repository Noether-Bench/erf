
    const bool use_phys_height = is_stretched_mesh();

    ParmParse problem_parms("prob");
    Real T_0 = amrex::Real(300.0); problem_parms.query("T_0", T_0);

    Real x_c = zero; problem_parms.query("x_c", x_c);
    Real x_r = zero; problem_parms.query("x_r", x_r);
    Real y_c = zero; problem_parms.query("y_c", y_c);
    Real y_r = zero; problem_parms.query("y_r", y_r);
    Real z_c = zero; problem_parms.query("z_c", z_c);
    Real z_r = zero; problem_parms.query("z_r", z_r);

    Real bubble_temp_amp            = -amrex::Real(15.0); problem_parms.query("bubble_temp_amp", bubble_temp_amp);
    bool offset_is_air_temp = true ; problem_parms.query("offset_is_air_temp", offset_is_air_temp);
    bool use_rho_disturb = true       ; problem_parms.query("use_rho_disturb", use_rho_disturb);

    bool use_moist_bubble = false; problem_parms.query("use_moist_bubble", use_moist_bubble);
    Real bubble_theta_peak  = two; problem_parms.query("bubble_theta_peak", bubble_theta_peak);
    Real equiv_theta = amrex::Real(320.0); problem_parms.query("equiv_theta",equiv_theta);
    Real total_water_init = amrex::Real(0.02); problem_parms.query("total_water_init", total_water_init);
    bool use_fitted_sat = false; problem_parms.query("use_empirical_psat",use_fitted_sat);
    const SaturationFormula saturation_formula = use_fitted_sat ? SaturationFormula::FitCurve : SolverSettings::saturation_scheme;

    std::vector<std::string> m_kinds;
    int m_num_kinds = 0;
    const int m_comps_per_species = 2;
    const int m_first_species_comp = RhoMoist6_comp+1;

    m_kinds.clear();
    ParmParse moisture_parms("super_droplets_moisture");
    std::string kind_key = "species";
    if (moisture_parms.contains(kind_key.c_str())) {
        int n_species = moisture_parms.countval(kind_key.c_str());
        std::string kind_name;
        for (int i = 0; i < n_species; i++) {
            moisture_parms.get(kind_key.c_str(), kind_name, i);
            m_kinds.push_back(kind_name);
        }
    }

    m_num_kinds = m_kinds.size();

    std::vector<amrex::Real> m_species_qv_init = std::vector<amrex::Real>(m_num_kinds,zero);
    for (int i = 0; i < m_num_kinds; i++) {
        std::string qv_init_key = "qv_init_" + m_kinds[i];
        problem_parms.query(qv_init_key.c_str(), m_species_qv_init[i]);
    }

    AMREX_ALWAYS_ASSERT(sc.moist_physics_kind == MoistureScheme::LagrangianDroplets);

    const auto khi     = geomdata.Domain().bigEnd()[2];
    const Real dz      = geomdata.CellSize()[2];

#ifndef AMREX_USE_GPU
    if (T_0 <= 0)
    {
        amrex::Print() << "Ignoring T_0 = " << T_0
                       << ", background fields should have been initialized with sim.startup_mode"
                       << std::endl;
    }
#endif

    const Real rdOverCp   = sc.rdOverCp;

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
            HydrostaticUtils::build_hse_flat(h_t.data(), h_r.data(), h_p.data(),
                                                     host_vapor.data(), physical_z_levels[lev].data(), khi, total_water_init, equiv_theta, saturation_formula, sc.gravity);
        } else {
            HydrostaticUtils::build_hse_flat(h_t.data(), h_r.data(), h_p.data(),
                                                     host_vapor.data(), dz, geomdata.ProbLo(2), khi, total_water_init, equiv_theta, saturation_formula, sc.gravity);
        }

        Gpu::copy(Gpu::hostToDevice, h_r.begin(), h_r.end(), d_r.begin());
        Gpu::copy(Gpu::hostToDevice, h_p.begin(), h_p.end(), d_p.begin());
        Gpu::copy(Gpu::hostToDevice, h_t.begin(), h_t.end(), d_t.begin());
        Gpu::copy(Gpu::hostToDevice, host_vapor.begin(), host_vapor.end(), dev_vapor.begin());

        Real* pot_temp_ambient   = d_t.data();
        Real* pres_ambient   = d_p.data();
        Real* vapor_ambient = dev_vapor.data();

        int zone_id = -1;

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k)
        {
            const auto prob_lo         = geomdata.ProbLo();
            const auto dx              = geomdata.CellSize();

            const auto x = prob_lo[0] + (i + half_value) * dx[0];
            const auto y = prob_lo[1] + (j + half_value) * dx[1];
            const auto z = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];

            Real rad, pot_temp_change, pot_temp_total, rho, RH;

            rad = zero;
            if (x_r > 0) rad += amrex::Math::powi<2>((x - x_c)/x_r);
            if (y_r > 0) rad += amrex::Math::powi<2>((y - y_c)/y_r);
            if (z_r > 0) rad += amrex::Math::powi<2>((z - z_c)/z_r);
            rad = std::sqrt(rad);

            if (rad <= one){
                pot_temp_change = bubble_theta_peak*amrex::Math::powi<2>(std::cos(PI*rad/two));
            } else {
                pot_temp_change = zero;
            }

            pot_temp_total  = pot_temp_ambient[k]*(pot_temp_change/amrex::Real(300.0) + one);
            Real T = getTempFromPressureTheta(pres_ambient[k], pot_temp_total, dry_r_over_spheat);
            rho    = pres_ambient[k]/(R_d*T*(one + vapor_over_dry_r*vapor_ambient[k]));
            RH     = one;
            Real vapor_hot = HydrostaticUtils::mixing_ratio_from_rh(pres_ambient[k], T, RH, saturation_formula, zone_id);

            Real temp_ambient   = getTempFromPressureTheta(pres_ambient[k], pot_temp_ambient[k], dry_r_over_spheat);
            Real rho_ambient = pres_ambient[k]/(R_d*temp_ambient*(one + vapor_over_dry_r*vapor_ambient[k]));

            state_disturbance(i, j, k, RhoPotTemp_comp) = rho*pot_temp_total - rho_ambient*pot_temp_ambient[k]*(one + vapor_over_dry_r*vapor_ambient[k]);
            state_disturbance(i, j, k, ConsDensity_comp)      = rho - rho_ambient*(one + total_water_init);

            state_disturbance(i, j, k, RhoMoist1_comp) = rho*vapor_hot;
        });

        Gpu::streamSynchronize();
    } else {
        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const auto prob_lo         = geomdata.ProbLo();
            const auto dx              = geomdata.CellSize();

            const Real x = prob_lo[0] + (i + half_value) * dx[0];
            const Real y = prob_lo[1] + (j + half_value) * dx[1];
            const Real z = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];


            Real L = zero;
            if (x_r > 0) L += amrex::Math::powi<2>((x - x_c)/x_r);
            if (y_r > 0) L += amrex::Math::powi<2>((y - y_c)/y_r);
            if (z_r > 0) L += amrex::Math::powi<2>((z - z_c)/z_r);
            L = std::sqrt(L);
            Real dT;
            if (L > one) {
                dT = zero;
            }
            else {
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
                state_disturbance(i,j,k,RhoPotTemp_comp) = zero;
                state_disturbance(i,j,k,ConsDensity_comp     ) = getRhoThetaFromPressure(hydrostatic_pressure(i,j,k)) / pot_temp_perturbed - hydrostatic_density(i,j,k);
            }
            else
            {
                state_disturbance(i,j,k,ConsDensity_comp)      = zero;
                state_disturbance(i,j,k,RhoPotTemp_comp) = hydrostatic_density(i,j,k) * pot_temp_perturbed - getRhoThetaFromPressure(hydrostatic_pressure(i,j,k));
            }

        });
    }

    auto spec_count = m_num_kinds;
    auto nstart = m_first_species_comp;
    int species_comp_count = state_disturbance.nComp() - nstart;
    AMREX_ALWAYS_ASSERT(spec_count*m_comps_per_species == species_comp_count);
    Gpu::DeviceVector<Real> qv_init_device(spec_count);
    Gpu::copy( Gpu::hostToDevice,
               m_species_qv_init.begin(),
               m_species_qv_init.end(),
               qv_init_device.begin() );
    auto vapor_arr = qv_init_device.data();

    ParallelFor(bx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const auto prob_lo         = geomdata.ProbLo();
        const auto dx              = geomdata.CellSize();

        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];

        amrex::Real L = zero;
        if (x_r > 0) L += amrex::Math::powi<2>((x - x_c)/x_r);
        if (y_r > 0) L += amrex::Math::powi<2>((y - y_c)/y_r);
        if (z_r > 0) L += amrex::Math::powi<2>((z - z_c)/z_r);
        L = std::sqrt(L);

        if (L < one) {
            auto rho = state(i,j,k,ConsDensity_comp) + state_disturbance(i,j,k,ConsDensity_comp);
            for (int ns = 0; ns < spec_count; ns++) {
                state_disturbance(i, j, k, nstart+2*ns)   = rho*vapor_arr[ns];
                state_disturbance(i, j, k, nstart+2*ns+1) = zero;
            }
        }
    });

    Gpu::streamSynchronize();
