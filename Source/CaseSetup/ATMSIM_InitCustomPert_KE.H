
    ParmParse pp("prob");

    Real PERT_ENERGY  = zero; pp.query("PERT_ENERGY", PERT_ENERGY);
    Real kin_energy_decay_height = -1; pp.query("kin_energy_decay_height", kin_energy_decay_height);
    Real kin_energy_decay_order  =  1; pp.query("kin_energy_decay_order" , kin_energy_decay_order );

    const bool use_eb = (sc.terrain_mode == TerrainKind::EB);
    const int klo = geomdata.Domain().smallEnd(2);
    if (kin_energy_decay_height > 0 &&
        state_disturbance.nComp() > RhoTurbEnergy_comp) {
        amrex::Print() << "Initial KE profile (order " << kin_energy_decay_order
                       << ") will extend up to " << kin_energy_decay_height
                       << std::endl;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(klo == bx.smallEnd(2),
        "Vertical decomposition with KE initialization is not allowed.");
    }

    if (state_disturbance.nComp() > RhoTurbEnergy_comp) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(PERT_ENERGY >= zero,
            "PERT_ENERGY must be non-negative.");

        ParallelFor(bx, [=,one_dev=one] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            state_disturbance(i, j, k, RhoTurbEnergy_comp) = hydrostatic_density(i,j,k) * PERT_ENERGY;
            if (kin_energy_decay_height > 0) {
                const Real z_sfc_val = (use_eb) ? zero :
                        fourth * ( z_node_heights(i  ,j  ,klo) + z_node_heights(i+1,j  ,klo)
                                 + z_node_heights(i  ,j+1,klo) + z_node_heights(i+1,j+1,klo) );
                const Real z_above_terrain = z_cc_field(i,j,k) - z_sfc_val;
                state_disturbance(i, j, k, RhoTurbEnergy_comp) *= max(
                    std::pow(1 - min(z_above_terrain/kin_energy_decay_height,one_dev), kin_energy_decay_order),
                    amrex::Real(1e-12));
            }
        });
    }
