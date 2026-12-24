
    const bool use_phys_height = is_stretched_mesh();
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);
    const Real phys_top_height  = physical_z_top(geomdata, lev);

    ParmParse problem_parms("prob");

    Real ref_density = zero; problem_parms.query("ref_density", ref_density);
    Real T_0   = zero; problem_parms.query("T_0", T_0);
    Real A_0   = one; problem_parms.query("A_0", A_0);
    Real PERT_ENERGY  = amrex::Real(0.1); problem_parms.query("PERT_ENERGY", PERT_ENERGY);

    Real temp_disturb_amp = zero; problem_parms.query("temp_disturb_amp", temp_disturb_amp);
    Real moisture_pert_magnitude = zero; problem_parms.query("moisture_pert_magnitude", moisture_pert_magnitude);

    Real disturb_depth = amrex::Real(100.0); problem_parms.query("disturb_depth", disturb_depth);

    Real disturb_amp_T = zero; problem_parms.query("disturb_amp_T", disturb_amp_T);
    Real pert_qv_increment = zero; problem_parms.query("pert_qv_increment", pert_qv_increment);

    Real disturb_cycles_T = amrex::Real(5.0); problem_parms.query("disturb_cycles_T", disturb_cycles_T);
    Real pert_qv_cycles = amrex::Real(5.0); problem_parms.query("pert_qv_cycles", pert_qv_cycles);

    Real prob_lo_x = geomdata.ProbLo(0);
    Real prob_hi_x = geomdata.ProbHi(0);

    Real wavenum_x = disturb_cycles_T  * two * PI / (prob_hi_x - prob_lo_x);
    Real qv_wavenumber = pert_qv_cycles * two * PI / (prob_hi_x - prob_lo_x);

    Real  pert_temp_fac = disturb_amp_T  * std::exp(half_value) / disturb_depth;
    Real qv_pert_scale = pert_qv_increment * std::exp(half_value) / disturb_depth;

    const bool moisture_active = (sc.moist_physics_kind != MoistureScheme::None);
    const bool hold_density = (sc.density_pinned[lev] == 1);

    const Real rdOverCp   = sc.rdOverCp;

    ParallelForRNG(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* prob_hi = geomdata.ProbHi();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = use_phys_height ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_cc(i,j,z_surface_node);

        const Real xc = half_value * (prob_lo[0] + prob_hi[0]);
        const Real yc = half_value * (prob_lo[1] + prob_hi[1]);
        const Real zc = half_value * (phys_base_height + phys_top_height);

        const Real r  = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc) + (z-zc)*(z-zc));

        if ((z_above_terrain <= disturb_depth) && (temp_disturb_amp != zero)) {
            Real uniform_draw = amrex::Random(engine);
            state_disturbance(i, j, k, RhoPotTemp_comp) = (uniform_draw*two - one)*temp_disturb_amp;
        }
        if (moisture_active && (z_above_terrain <= disturb_depth) && (moisture_pert_magnitude != zero)) {
            Real uniform_draw = amrex::Random(engine);
            state_disturbance(i, j, k, RhoMoist1_comp) = (uniform_draw*two - one)*moisture_pert_magnitude;
        }
        state_disturbance(i, j, k, RhoTracer_comp) = A_0 * std::exp(-amrex::Real(10.)*r*r);

        state_disturbance(i, j, k, RhoTurbEnergy_comp) = PERT_ENERGY;

        if (disturb_amp_T != zero)
        {
            const Real zl = z_above_terrain / disturb_depth;
            const Real z_decay = std::exp(-half_value * zl * zl);

            Real masstheta  = state(i,j,k,RhoPotTemp_comp);
            Real rho       = state(i,j,k,ConsDensity_comp);
            Real qv        = (moisture_active) ? state(i,j,k,RhoMoist1_comp) / rho : zero;
            Real temp_base      = getTempFromRhoRhoTheta(rho,masstheta,qv);
            Real P         = getPressureFromRhoTheta(masstheta,qv);

            Real temp_pert    = pert_temp_fac * z_decay * z_above_terrain * std::cos(wavenum_x * (x - xc));
            Real temp_new     = temp_base + temp_pert;

            Real pot_temp_adjusted = getThetaFromTempPressure(temp_new,P,rdOverCp);
            Real rho_updated    = getRhoFromThetaPressure(pot_temp_adjusted,P,rdOverCp,qv);

            if (hold_density) {
                state_disturbance(i, j, k, RhoPotTemp_comp) += rho * pot_temp_adjusted - masstheta;
            } else {
                state_disturbance(i, j, k, ConsDensity_comp) = rho_updated - rho;
            }
        }

        if (moisture_active && (disturb_amp_T != zero || pert_qv_increment != zero))
        {
            const Real zl = z_above_terrain / disturb_depth;
            const Real z_decay = std::exp(-half_value * zl * zl);

            Real rho_prior = state(i,j,k,ConsDensity_comp);
            Real rho_updated = hold_density ? rho_prior : rho_prior + state_disturbance(i,j,k,ConsDensity_comp);

            Real qv_prior = state(i,j,k,RhoMoist1_comp) / rho_prior;
            Real qv_next_pert = qv_prior + qv_pert_scale * z_decay * z_above_terrain * std::cos(qv_wavenumber * (x - xc));

            state_disturbance(i, j, k, RhoMoist1_comp) += rho_updated * qv_next_pert - rho_prior * qv_prior;
        }
    });
