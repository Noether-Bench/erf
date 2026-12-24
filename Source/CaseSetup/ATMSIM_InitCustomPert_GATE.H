
    const bool use_phys_height = is_stretched_mesh();
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);
    const Real phys_top_height  = physical_z_top(geomdata, lev);

    ParmParse pp("prob");

    amrex::Real ref_density = zero; pp.query("ref_density", ref_density);
    amrex::Real T_0   = zero; pp.query("T_0"  , T_0);
    amrex::Real A_0   = one; pp.query("A_0"  , A_0);
    amrex::Real PERT_ENERGY  = amrex::Real(0.1); pp.query("PERT_ENERGY" , PERT_ENERGY);

    Real  temp_disturb_amp   =   zero; pp.query("temp_disturb_amp", temp_disturb_amp);
    Real qv_disturb_amp   =   zero; pp.query("qv_disturb_amp", qv_disturb_amp);
    Real disturb_depth = amrex::Real(100.0); pp.query("disturb_depth", disturb_depth);
    bool use_custom_tke      = false; pp.query("use_custom_tke", use_custom_tke);

    Real disturb_amp_T     =   zero; pp.query("disturb_amp_T", disturb_amp_T);
    Real pert_qv_increment    =   zero; pp.query("pert_qv_increment", pert_qv_increment);
    Real disturb_cycles_T  =   amrex::Real(5.0); pp.query("disturb_cycles_T", disturb_cycles_T);
    Real pert_qv_cycles =   amrex::Real(5.0); pp.query("pert_qv_cycles", pert_qv_cycles);

    auto domain_lower_coords = geomdata.ProbLo();
    auto domain_upper_coords = geomdata.ProbHi();

    Real wavenum_x  = disturb_cycles_T  * two * PI / (domain_upper_coords[0] - domain_lower_coords[0]);
    Real qv_wavenumber  = pert_qv_cycles * two * PI / (domain_upper_coords[0] - domain_lower_coords[0]);
    Real pert_temp_fac  = disturb_amp_T  * std::exp(half_value) / disturb_depth;
    Real qv_pert_scale = pert_qv_increment * std::exp(half_value) / disturb_depth;

    const bool moisture_active = (sc.moist_physics_kind != MoistureScheme::None);

    const Real rdOverCp   = sc.rdOverCp;

    ParallelForRNG(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const RandomEngine& engine) noexcept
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

        const bool use_temp_noise  = (z_above_terrain <= disturb_depth) && (temp_disturb_amp != zero);
        const bool use_vapor_noise = moisture_active && (z_above_terrain <= disturb_depth) && (qv_disturb_amp != zero);
        const bool sine_temp_on   = (disturb_amp_T != zero);
        const bool sine_qv_on  = moisture_active && (pert_qv_increment != zero);

        Real dT  = zero;
        Real dqv = zero;
        if (use_temp_noise) {
            Real uniform_draw = amrex::Random(engine);
            dT += (uniform_draw*two - one)*temp_disturb_amp;
        }
        if (use_vapor_noise) {
            Real uniform_draw = amrex::Random(engine);
            dqv += (uniform_draw*two - one)*qv_disturb_amp;
        }
        if (sine_temp_on || sine_qv_on) {
            const Real zl = z_above_terrain / disturb_depth;
            const Real z_decay = std::exp(-half_value * zl * zl);
            if (sine_temp_on)  { dT  += pert_temp_fac  * z_decay * z_above_terrain * std::cos(wavenum_x * (x - xc)); }
            if (sine_qv_on) { dqv += qv_pert_scale * z_decay * z_above_terrain * std::cos(qv_wavenumber * (x - xc)); }
        }

        if (use_temp_noise || sine_temp_on || use_vapor_noise || sine_qv_on) {
            Real drho, delta_rhoqv;
            atmsim_moist_perturbation::disturb_temp_and_vapor(
                state(i,j,k,ConsDensity_comp), state(i,j,k,RhoPotTemp_comp),
                moisture_active ? state(i,j,k,RhoMoist1_comp) : zero, dT, dqv,
                use_temp_noise || sine_temp_on, moisture_active, rdOverCp, drho, delta_rhoqv);
            if (use_temp_noise || sine_temp_on) {
                state_disturbance(i, j, k, ConsDensity_comp) = drho;
                state_disturbance(i, j, k, RhoPotTemp_comp) = zero;
            }
            if (moisture_active) { state_disturbance(i, j, k, RhoMoist1_comp) = delta_rhoqv; }
        }

        state_disturbance(i, j, k, RhoTracer_comp) = A_0 * std::exp(-amrex::Real(10.)*r*r);

        if (use_custom_tke) {
            state_disturbance(i, j, k, RhoTurbEnergy_comp) = (one - z/phys_top_height) * hydrostatic_density(i,j,k);
        } else {
            state_disturbance(i, j, k, RhoTurbEnergy_comp) = PERT_ENERGY;
        }

        if (moisture_active) {
            state_disturbance(i, j, k, RhoMoist2_comp) = state_disturbance(i,j,k,ConsDensity_comp)
                                            * state(i,j,k,RhoMoist2_comp) / state(i,j,k,ConsDensity_comp);
        }
    });
