
    const bool use_phys_height = is_stretched_mesh();
    const Real phys_base_height  = physical_z_bottom(geomdata, lev);

    ParmParse vel_input_parser("sim");
    InitialSource startup_mode = InitialSource::None;
    vel_input_parser.query_enum_case_insensitive("startup_mode",startup_mode);

    ParmParse vel_input_parser_prob("prob");
    Real ref_density =   one; vel_input_parser_prob.query("ref_density", ref_density);

    if (startup_mode == InitialSource::Uniform)
    {
        double rotation_period;
        vel_input_parser.get("rotational_time_period", rotation_period);
        Real coriolis_freq = static_cast<Real>(4.0 * PI / rotation_period);

        Real Az;
        vel_input_parser.get("shear_viscosity", Az);
        Az = Az / ref_density;

        Vector<Real> boundary_layer_geo_wind(3);
        vel_input_parser.queryarr("boundary_layer_geo_wind",boundary_layer_geo_wind);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                                         (amrex::Math::abs(boundary_layer_geo_wind[1]) < amrex::Real(1.0e-15)) &&
                                         (amrex::Math::abs(boundary_layer_geo_wind[2]) < amrex::Real(1.0e-15)),
                                         "Ekman Spiral uses geostrophic forcing of the form (V_0, 0, 0)");
        const Real u_0 = boundary_layer_geo_wind[0];

        const Real DE = std::sqrt(two * Az / coriolis_freq);
        const Real a = one / DE;

        ParallelFor(xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const auto dx = geomdata.CellSize();
            const Real z = use_phys_height ? atmsim_prob_heights::xface_height(i,j,k,z_node_heights) - phys_base_height : (k + half_value) * dx[2];

            x_vel_disturbance(i, j, k) = u_0 * (one - std::exp(-a * z) * std::cos(-a * z));
        });

        ParallelFor(ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const auto dx = geomdata.CellSize();
            const Real z = use_phys_height ? atmsim_prob_heights::yface_height(i,j,k,z_node_heights) - phys_base_height : (k + half_value) * dx[2];

            y_vel_disturbance(i, j, k) = -u_0 * std::exp(-a * z) * std::sin(-a * z);
        });

        ParallelFor(zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            z_vel_disturbance(i, j, k) = zero;
        });
    }
