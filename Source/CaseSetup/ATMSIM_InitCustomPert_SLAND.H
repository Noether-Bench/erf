
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);
    const Real phys_top_height  = physical_z_top(geomdata, lev);

    ParmParse pp("prob");

    Real A_0 = amrex::Real(1.0); pp.query("A_0", A_0);
    Real PERT_ENERGY = amrex::Real(0.1); pp.query("PERT_ENERGY", PERT_ENERGY);

    Real temp_disturb_amp = amrex::Real(0.0); pp.query("temp_disturb_amp", temp_disturb_amp);
    Real qv_disturb_amp = amrex::Real(0.0); pp.query("qv_disturb_amp", qv_disturb_amp);
    Real disturb_depth = amrex::Real(200.0); pp.query("disturb_depth", disturb_depth);
    bool use_custom_tke = false; pp.query("use_custom_tke", use_custom_tke);

    const bool moisture_active = (sc.moist_physics_kind != MoistureScheme::None);
    const bool terrain_enabled = (sc.terrain_mode != TerrainKind::None);
    const bool density_is_fixed = (sc.density_pinned[lev] == 1);
    const Real rdOverCp = sc.rdOverCp;

    ParallelForRNG(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k,
                                             const RandomEngine& engine) noexcept
    {
        const Real* prob_lo = geomdata.ProbLo();
        const Real* prob_hi = geomdata.ProbHi();
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = terrain_enabled ? z_cc_field(i, j, k) : prob_lo[2] + (k + half_value) * dx[2];
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_cc(i,j,z_surface_node);

        const Real xc = half_value * (prob_lo[0] + prob_hi[0]);
        const Real yc = half_value * (prob_lo[1] + prob_hi[1]);
        const Real zc = half_value * (phys_base_height + phys_top_height);
        const Real r = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc) + (z-zc)*(z-zc));

        if (disturb_depth > zero && z_above_terrain <= disturb_depth &&
            temp_disturb_amp != zero) {
            const Real masstheta = state(i,j,k,RhoPotTemp_comp);
            const Real rho = state(i,j,k,ConsDensity_comp);
            const Real qv = (moisture_active) ? state(i,j,k,RhoMoist1_comp) / rho : zero;
            const Real temp_base = getTempFromRhoRhoTheta(rho, masstheta, qv);
            const Real P = getPressureFromRhoTheta(masstheta, qv);

            const Real uniform_draw = amrex::Random(engine);
            const Real temp_new = temp_base + temp_disturb_amp * (one - two * uniform_draw)
                              * (one - z_above_terrain / disturb_depth);
            const Real pot_temp_adjusted = getThetaFromTempPressure(temp_new, P, rdOverCp);
            const Real rho_updated = getRhoFromThetaPressure(pot_temp_adjusted, P, rdOverCp, qv);

            if (density_is_fixed) {
                state_disturbance(i, j, k, ConsDensity_comp) = zero;
                state_disturbance(i, j, k, RhoPotTemp_comp) =
                    hydrostatic_density(i, j, k) * (pot_temp_adjusted - (masstheta / rho));
            } else {
                state_disturbance(i, j, k, ConsDensity_comp) = rho_updated - rho;
                state_disturbance(i, j, k, RhoPotTemp_comp) = zero;
            }
        }

        state_disturbance(i, j, k, RhoTracer_comp) = A_0 * exp(-amrex::Real(10.0)*r*r);

        if (use_custom_tke) {
            state_disturbance(i, j, k, RhoTurbEnergy_comp) =
                (one - z / phys_top_height) * hydrostatic_density(i,j,k);
        } else {
            state_disturbance(i, j, k, RhoTurbEnergy_comp) = PERT_ENERGY;
        }

        if (moisture_active) {
            state_disturbance(i, j, k, RhoMoist1_comp) = zero;
            state_disturbance(i, j, k, RhoMoist2_comp) = zero;
            if (z_above_terrain <= disturb_depth && qv_disturb_amp != zero) {
                const Real rho_prior = state(i,j,k,ConsDensity_comp);
                const Real rho_updated = rho_prior + state_disturbance(i,j,k,ConsDensity_comp);
                const Real qv_prior = state(i,j,k,RhoMoist1_comp) / rho_prior;
                const Real uniform_draw = amrex::Random(engine);
                const Real qv_next_pert = qv_prior +
                    (two * uniform_draw - one) * qv_disturb_amp;
                state_disturbance(i, j, k, RhoMoist1_comp) =
                    rho_updated * qv_next_pert - rho_prior * qv_prior;
            }
        }
    });
