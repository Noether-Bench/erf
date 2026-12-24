
    ParmParse problem_parms("prob");

    int use_hash_rng = 0;
    int seed_is_pinned = 0;
    long random_seed = -1;
    {
        ParmParse pp_atmsim("sim");
        pp_atmsim.query("use_hash_rng", use_hash_rng);
        pp_atmsim.query("seed_is_pinned", seed_is_pinned);
        pp_atmsim.query("random_seed", random_seed);
    }
    const std::uint64_t init_rng_seed = seed_is_pinned
        ? std::uint64_t(1024)
        : ((random_seed >= 0) ? static_cast<std::uint64_t>(random_seed) : std::uint64_t(0));
    constexpr int temp_rng_stream = 0;

    Real ref_density = amrex::Real(0); problem_parms.query("ref_density", ref_density);
    Real T_0   = amrex::Real(0); problem_parms.query("T_0", T_0);
    Real A_0   = amrex::Real(1); problem_parms.query("A_0", A_0);
    Real PERT_ENERGY  = amrex::Real(0.1); problem_parms.query("PERT_ENERGY", PERT_ENERGY);
    Real rho_kin_init = -1; problem_parms.query("rho_kin_init", rho_kin_init);

    Real kin_energy_decay_height = -1; problem_parms.query("kin_energy_decay_height", kin_energy_decay_height);
    Real kin_energy_decay_order  =  1; problem_parms.query("kin_energy_decay_order", kin_energy_decay_order);

    Real temp_disturb_amp = amrex::Real(0); problem_parms.query("temp_disturb_amp", temp_disturb_amp);
    bool use_rhotheta_disturb = true; problem_parms.query("use_rhotheta_disturb", use_rhotheta_disturb);

    Real disturb_amp_U = amrex::Real(0); problem_parms.query("disturb_amp_U", disturb_amp_U);
    Real disturb_amp_V = amrex::Real(0); problem_parms.query("disturb_amp_V", disturb_amp_V);
    Real disturb_depth = amrex::Real(100.0); problem_parms.query("disturb_depth", disturb_depth);

    Real disturb_amp_T    = amrex::Real(0); problem_parms.query("disturb_amp_T", disturb_amp_T);

    Real bubble_theta_excess  = amrex::Real(0);
    const bool bubble_excess_given = problem_parms.query("bubble_theta_excess", bubble_theta_excess);
    Real bubble_center_x = amrex::Real(0); problem_parms.query("bubble_center_x", bubble_center_x);
    Real bubble_center_y = amrex::Real(0); problem_parms.query("bubble_center_y", bubble_center_y);
    Real bubble_center_z = amrex::Real(0); problem_parms.query("bubble_center_z", bubble_center_z);
    Real bubble_radius_x = amrex::Real(0); problem_parms.query("bubble_radius_x", bubble_radius_x);
    Real bubble_radius_y = amrex::Real(0); problem_parms.query("bubble_radius_y", bubble_radius_y);
    Real bubble_radius_z = amrex::Real(0); problem_parms.query("bubble_radius_z", bubble_radius_z);
    const bool use_bubble = (bubble_theta_excess != amrex::Real(0));
    const bool reports_here = bx.contains(geomdata.Domain().smallEnd());
    if (use_bubble) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(bubble_theta_excess) &&
            std::isfinite(bubble_center_x) && std::isfinite(bubble_center_y) && std::isfinite(bubble_center_z),
            "prob.bubble_theta_excess and prob.bubble_center_x, bubble_center_y, bubble_center_z must be finite numbers");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(bubble_radius_x > 0 && bubble_radius_y > 0 && bubble_radius_z > 0 &&
            std::isfinite(bubble_radius_x) && std::isfinite(bubble_radius_y) && std::isfinite(bubble_radius_z),
            "prob.bubble_theta_excess needs positive, finite prob.bubble_radius_x, bubble_radius_y and bubble_radius_z");
        if (reports_here) {
            amrex::AllPrint() << "Level " << lev << ": adding a warm risingblob prob.bubble_theta_excess = " << bubble_theta_excess
                              << " K at (" << bubble_center_x << ", " << bubble_center_y << ", " << bubble_center_z
                              << ") m with radii (" << bubble_radius_x << ", " << bubble_radius_y << ", "
                              << bubble_radius_z << ") m, "
                              << (sc.density_pinned[lev] ? "at the fixed density" : "at constant pressure")
                              << std::endl;
        }
    } else {
        const bool bubble_inputs_given =
            problem_parms.contains("bubble_center_x") || problem_parms.contains("bubble_center_y") ||
            problem_parms.contains("bubble_center_z") || problem_parms.contains("bubble_radius_x") ||
            problem_parms.contains("bubble_radius_y") || problem_parms.contains("bubble_radius_z");
        if (bubble_inputs_given) {
            if (!bubble_excess_given) {
                amrex::Abort("prob.bubble_center_x/y_c/z_c/x_r/y_r/z_r are set but prob.bubble_theta_excess is not: "
                             "set prob.bubble_theta_excess (the risingblob's pottemp excess in K) or remove them");
            } else if (reports_here) {
                amrex::AllPrint() << "WARNING: prob.bubble_theta_excess = 0, so the prob.bubble_* center and "
                                  << "radii are not used" << std::endl;
            }
        }
    }
    const bool bubble_density_fixed = (sc.density_pinned[lev] != 0);
    Real disturb_cycles_T = amrex::Real(5.0); problem_parms.query("disturb_cycles_T", disturb_cycles_T);

    const Real prob_lo_x = geomdata.ProbLo(0);
    const Real prob_hi_x = geomdata.ProbHi(0);
    const Real prob_lo_y = geomdata.ProbLo(1);
    const Real prob_hi_y = geomdata.ProbHi(1);
    const Real prob_lo_z = physical_z_bottom(geomdata, lev);
    const Real prob_hi_z = physical_z_top(geomdata, lev);
    const Real dx = geomdata.CellSize(0);
    const Real dy = geomdata.CellSize(1);

    const Real xc = half_value * (prob_lo_x + prob_hi_x);
    const Real yc = half_value * (prob_lo_y + prob_hi_y);
    const Real zc = half_value * (prob_lo_z + prob_hi_z);

    const bool use_sine_temp = (disturb_amp_T != amrex::Real(0)) &&
                                  (disturb_depth > amrex::Real(0));
    const Real wavenum_x = disturb_cycles_T * two * PI / (prob_hi_x - prob_lo_x);
    const Real pert_temp_fac = use_sine_temp
                    ? disturb_amp_T * std::exp(half_value) / disturb_depth
                    : amrex::Real(0);

    const bool moisture_active = (sc.moist_physics_kind != MoistureScheme::None);
    const Real rdOverCp        = sc.rdOverCp;

    if (kin_energy_decay_height > 0 &&
        state_disturbance.nComp() > RhoTurbEnergy_comp) {
        amrex::Print() << "Initial KE profile (order " << kin_energy_decay_order
                       << ") will extend up to " << kin_energy_decay_height
                       << std::endl;
    }

#ifndef AMREX_USE_GPU
    if (disturb_depth > 0) {
        if (temp_disturb_amp != amrex::Real(0)) {
            if (use_rhotheta_disturb) {
                amrex::Print() << "Adding random rho*pottemp perturbations" << std::endl;
            } else {
                amrex::Print() << "Adding random pottemp perturbations" << std::endl;
            }
        }
        if (use_sine_temp) {
            amrex::Print() << "Adding sinusoidal temperature perturbations "
                           << disturb_amp_T << " over " << disturb_cycles_T
                           << " periods" << std::endl;
        }
    }
    if (use_sine_temp && sc.density_pinned[lev]) {
        amrex::Print() << "WARNING: prob.disturb_amp_T has no effect at level " << lev
                       << " because density_pinned is set there" << std::endl;
    }
#endif

    ParallelForRNG(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const Real x = prob_lo_x + (i + half_value) * dx;
        const Real y = prob_lo_y + (j + half_value) * dy;
        const Real z = z_cc_field(i,j,k);
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_cc(i,j,z_surface_node);

        const Real r  = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc) + (z-zc)*(z-zc));

        if ((z_above_terrain <= disturb_depth) && (temp_disturb_amp != amrex::Real(0))) {
            Real uniform_draw;
            if (use_hash_rng) {
                uniform_draw = atmsim_hash_rng::hash_unit_interval(
                    i, j, k, temp_rng_stream, lev, init_rng_seed);
            } else {
                uniform_draw = amrex::Random(engine);
            }
            state_disturbance(i, j, k, RhoPotTemp_comp) = (uniform_draw*amrex::Real(2) - amrex::Real(1))*temp_disturb_amp;
            if (!use_rhotheta_disturb) {
                state_disturbance(i, j, k, RhoPotTemp_comp) *= hydrostatic_density(i,j,k);
            }
        }

        if (use_bubble) {
            const Real rx = (x - bubble_center_x) / bubble_radius_x;
            const Real ry = (y - bubble_center_y) / bubble_radius_y;
            const Real rz = (z - bubble_center_z) / bubble_radius_z;
            const Real rr = std::sqrt(rx*rx + ry*ry + rz*rz);
            if (rr <= amrex::Real(1)) {
                const Real cb     = std::cos(half_value * PI * rr);
                const Real dtheta = bubble_theta_excess * cb * cb;
                const Real rho      = state(i,j,k,ConsDensity_comp);
                const Real masstheta = state(i,j,k,RhoPotTemp_comp);
                if (bubble_density_fixed) {
                    state_disturbance(i, j, k, RhoPotTemp_comp) += rho * dtheta;
                } else {
                    const Real advanced_density = masstheta / (masstheta / rho + dtheta);
                    state_disturbance(i, j, k, ConsDensity_comp) += advanced_density - rho;
                    if (moisture_active) {
                        state_disturbance(i, j, k, RhoMoist1_comp) += (advanced_density - rho) * state(i,j,k,RhoMoist1_comp) / rho;
                    }
                }
            }
        }

        if (use_sine_temp) {
            const Real zl   = z_above_terrain / disturb_depth;
            const Real z_decay = std::exp(-half_value * zl * zl);

            const Real rho      = state(i,j,k,ConsDensity_comp);
            const Real masstheta = state(i,j,k,RhoPotTemp_comp);
            const Real qv       = (moisture_active) ? state(i,j,k,RhoMoist1_comp) / rho : amrex::Real(0);

            const Real temp_base = getTempFromRhoRhoTheta(rho,masstheta,qv);
            const Real P    = getPressureFromRhoTheta(masstheta,qv);

            const Real temp_new      = temp_base + pert_temp_fac * z_decay * z_above_terrain * std::cos(wavenum_x * (x - xc));
            const Real pot_temp_adjusted = getThetaFromTempPressure(temp_new,P,rdOverCp);
            const Real advanced_density   = getRhoFromThetaPressure(pot_temp_adjusted,P,rdOverCp,qv);

            state_disturbance(i, j, k, ConsDensity_comp) += advanced_density - rho;
            if (moisture_active) {
                state_disturbance(i, j, k, RhoMoist1_comp) += (advanced_density - rho) * qv;
            }
        }

        state_disturbance(i, j, k, RhoTracer_comp) = A_0 * std::exp(-amrex::Real(10.)*r*r);

        if (state_disturbance.nComp() > RhoTurbEnergy_comp) {
            if (rho_kin_init > 0) {
                state_disturbance(i, j, k, RhoTurbEnergy_comp) = rho_kin_init;
            } else {
                state_disturbance(i, j, k, RhoTurbEnergy_comp) = hydrostatic_density(i,j,k) * PERT_ENERGY;
            }
            if (kin_energy_decay_height > 0) {
                state_disturbance(i, j, k, RhoTurbEnergy_comp) *= amrex::max(
                    std::pow(1 - amrex::min(z_above_terrain/kin_energy_decay_height,amrex::Real(1)), kin_energy_decay_order),
                    amrex::Real(1e-12));
            }
        }
    });
