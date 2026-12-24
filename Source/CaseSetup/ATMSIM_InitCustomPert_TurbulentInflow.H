
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);
    const Real phys_top_height  = physical_z_top(geomdata, lev);

    ParmParse pp("prob");

    Real ref_density = one; pp.query("ref_density", ref_density);
    Real T_0   = amrex::Real(300.0); pp.query("T_0", T_0);

    Real A_0   = one; pp.query("A_0", A_0);
    Real PERT_ENERGY  = amrex::Real(0.1); pp.query("PERT_ENERGY", PERT_ENERGY);

    Real kin_energy_decay_height = -1; pp.query("kin_energy_decay_height", kin_energy_decay_height);
    Real kin_energy_decay_order  =  1; pp.query("kin_energy_decay_order", kin_energy_decay_order);

    Real W_0 = zero; pp.query("W_0", W_0);
    Real U_0 = zero; pp.query("U_0", U_0);
    Real V_0 = zero; pp.query("V_0", V_0);

    Real x_vel_disturb_amp = zero; pp.query("x_vel_disturb_amp", x_vel_disturb_amp);
    Real y_vel_disturb_amp = zero; pp.query("y_vel_disturb_amp", y_vel_disturb_amp);
    Real z_vel_disturb_amp = zero; pp.query("z_vel_disturb_amp", z_vel_disturb_amp);
    Real temp_disturb_amp = zero; pp.query("temp_disturb_amp", temp_disturb_amp);
    bool use_rhotheta_disturb = true; pp.query("use_rhotheta_disturb", use_rhotheta_disturb);

    Real disturb_amp_U = zero; pp.query("disturb_amp_U", disturb_amp_U);
    Real disturb_amp_V = zero; pp.query("disturb_amp_V", disturb_amp_V);
    Real disturb_cycles_U = amrex::Real(5.0); pp.query("disturb_cycles_U", disturb_cycles_U);
    Real disturb_cycles_V = amrex::Real(5.0); pp.query("disturb_cycles_V", disturb_cycles_V);
    Real disturb_depth = amrex::Real(100.0); pp.query("disturb_depth", disturb_depth);

    const GpuArray<Real,AMREX_SPACEDIM> prob_lo{AMREX_D_DECL(geomdata.ProbLo(0), geomdata.ProbLo(1), geomdata.ProbLo(2))};
    const GpuArray<Real,AMREX_SPACEDIM> prob_hi{AMREX_D_DECL(geomdata.ProbHi(0), geomdata.ProbHi(1), geomdata.ProbHi(2))};

    if (kin_energy_decay_height > 0 &&
        state_disturbance.nComp() > RhoTurbEnergy_comp) {
        amrex::Print() << "Initial KE profile (order " << kin_energy_decay_order
                       << ") will extend up to " << kin_energy_decay_height
                       << std::endl;
    }

    if (disturb_depth > 0) {
        if ((disturb_amp_U != zero) || (disturb_amp_V != zero)) {
            amrex::Print() << "Adding divergence-free perturbations "
                           << disturb_amp_U << " " << disturb_amp_V
                           << std::endl;
        }
        if (x_vel_disturb_amp != zero) {
            amrex::Print() << "Adding random x-velocity perturbations" << std::endl;
        }
        if (y_vel_disturb_amp != zero) {
            amrex::Print() << "Adding random y-velocity perturbations" << std::endl;
        }
        if (temp_disturb_amp != zero) {
            if (use_rhotheta_disturb) {
                amrex::Print() << "Adding random rho*pottemp perturbations" << std::endl;
            } else {
                amrex::Print() << "Adding random pottemp perturbations" << std::endl;
            }
        }
    }

    ParallelForRNG(bx, [=,one_dev=one] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        const Real* dx = geomdata.CellSize();
        const Real x = prob_lo[0] + (i + half_value) * dx[0];
        const Real y = prob_lo[1] + (j + half_value) * dx[1];
        const Real z = z_cc_field(i,j,k);
        const Real z_above_terrain = z - atmsim_prob_heights::surface_height_cc(i,j,z_surface_node);

        const Real xc = half_value * (prob_lo[0] + prob_hi[0]);
        const Real yc = half_value * (prob_lo[1] + prob_hi[1]);
        const Real zc = half_value * (phys_base_height + phys_top_height);

        const Real r  = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc) + (z-zc)*(z-zc));

        if ((z_above_terrain <= disturb_depth) && (temp_disturb_amp != zero)) {
            Real uniform_draw = amrex::Random(engine);
            state_disturbance(i, j, k, RhoPotTemp_comp) = (uniform_draw*two - one_dev)*temp_disturb_amp;
            if (!use_rhotheta_disturb) {
                state_disturbance(i, j, k, RhoPotTemp_comp) *= hydrostatic_density(i,j,k);
            }
        }

        state_disturbance(i, j, k, RhoTracer_comp) = A_0 * std::exp(-amrex::Real(10.)*r*r);

        if (state_disturbance.nComp() > RhoTurbEnergy_comp) {
            state_disturbance(i, j, k, RhoTurbEnergy_comp) = hydrostatic_density(i,j,k) * PERT_ENERGY;
            if (kin_energy_decay_height > 0) {
                state_disturbance(i, j, k, RhoTurbEnergy_comp) *= max(
                    std::pow(1 - min(z_above_terrain/kin_energy_decay_height,one_dev), kin_energy_decay_order),
                    amrex::Real(1e-12));
            }
        }
    });
