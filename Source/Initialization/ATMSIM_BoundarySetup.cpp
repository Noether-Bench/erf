#include <AMReX_Vector.H>
#include <AMReX_BC_TYPES.H>
#include <AMReX_ParmParse.H>
#include <utility>
#include <ATMSIM.H>

using namespace amrex;

void ATMSIM::setup_physical_boundaries (bool& prim_theta_flag)
{
    bool basedensityweighted = false;
    for (int lev = 0; lev <= max_level; ++lev) {
        basedensityweighted = basedensityweighted || (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving);
    }

    auto f = [this,&prim_theta_flag,basedensityweighted,one_dev=one,zero_dev=zero] (std::string const& bc_name, Orientation ori)
    {
        m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori]       =  one_dev;
        m_bc_fixed_vals[BoundaryFieldIds::RhoPotTemp_bc_comp][ori]  = -one_dev;
        for (int n = BoundaryFieldIds::RhoTurbEnergy_bc_comp; n < BoundaryFieldIds::x_vel_bc; n++) {
            m_bc_fixed_vals[n][ori]                     = zero_dev;
        }

        m_bc_fixed_vals[BoundaryFieldIds::x_vel_bc][ori] = zero_dev;
        m_bc_fixed_vals[BoundaryFieldIds::y_vel_bc][ori] = zero_dev;
        m_bc_fixed_vals[BoundaryFieldIds::z_vel_bc][ori] = zero_dev;

        m_bc_gradient_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori]       = zero_dev;
        m_bc_gradient_vals[BoundaryFieldIds::RhoPotTemp_bc_comp][ori]  = zero_dev;

        m_bc_gradient_vals[BoundaryFieldIds::RhoTurbEnergy_bc_comp][ori]     = zero_dev;
        m_bc_gradient_vals[BoundaryFieldIds::RhoTracer_bc_comp][ori] = zero_dev;
        for (int n = BoundaryFieldIds::RhoMoist1_bc_comp; n < BoundaryFieldIds::x_vel_bc; n++) {
            m_bc_gradient_vals[n][ori]                     = zero_dev;
        }

        m_bc_gradient_vals[BoundaryFieldIds::x_vel_bc][ori] = zero_dev;
        m_bc_gradient_vals[BoundaryFieldIds::y_vel_bc][ori] = zero_dev;
        m_bc_gradient_vals[BoundaryFieldIds::z_vel_bc][ori] = zero_dev;

        for (int n = 0; n < NBOUNDARY_max; ++n) {
            m_scalar_wall_policy[n][ori] = atmsim_boundary_scalar::ScalarCondIntent::Unspecified;
        }

        std::string face_parm_prefix = input_namespace + "." + bc_name;
        ParmParse pp(face_parm_prefix);

        std::string face_kind_input;
        if (pp.queryAdd("type", face_kind_input) <= 0)
        {
            face_parm_prefix = bc_name;
            pp = ParmParse(face_parm_prefix);
            pp.queryAdd("type", face_kind_input);
        }

        std::string bc_type = amrex::toLower(face_kind_input);

        for (int n = 0; n < NBOUNDARY_max; ++n) { m_bc_input_flags[n][ori] = 0; }
        if (basedensityweighted && bc_type != "slipwall" && bc_type != "noslipwall" && pp.contains("density")) {
            Abort(face_parm_prefix + ".density must be omitted in basedensityweighted and pseudo-incompressible runs: "
                  "ATMSIM sets the inflow density -- the base state in an basedensityweighted run, and in a "
                  "pseudo-incompressible one the density that keeps rho*pottemp at rho0*theta_lowest with "
                  "the face's pottemp.  The face's pottemp, scalar, qv, qc and KE are made conserved "
                  "with it.");
        }

        auto impose_wall_scalar_bc = [this,ori] (int comp,
                                             const atmsim_boundary_scalar::ParsedScalarCondition& parsed)
        {
            using Intent = atmsim_boundary_scalar::ScalarCondIntent;
            if (parsed.intent == Intent::FixedConservedState ||
                parsed.intent == Intent::FixedPrimitiveValue) {
                m_bc_fixed_vals[comp][ori] = parsed.stored_scalar;
            } else if (parsed.intent == Intent::Neumann) {
                m_bc_gradient_vals[comp][ori] = parsed.stored_scalar;
            }
            m_scalar_wall_policy[comp][ori] = parsed.intent;
        };

        if (bc_type == "symmetry")
        {
              physical_bc_kind[ori] = ATMSIM_BC::symmetry;
            side_bc_kind[ori] = "Symmetry";
        }
        else if ( (ori.coordDir() != 2 && solveConfig.use_file_driven_bcs) || (bc_type == "outflow") )
        {
              physical_bc_kind[ori] = ATMSIM_BC::outflow;
            side_bc_kind[ori] = "Outflow";
        }
        else if (bc_type == "open")
        {
            AMREX_ASSERT_WITH_MESSAGE((ori.coordDir() != 2), "Open boundary not valid on zlo or zhi!");
              physical_bc_kind[ori] = ATMSIM_BC::open;
            side_bc_kind[ori] = "Open";
        }
        else if (bc_type == "high_order_outflow")
        {
            physical_bc_kind[ori] = ATMSIM_BC::high_order_outflow;
            side_bc_kind[ori] = "High_order_outflow";
        }

        else if (bc_type == "inflow" || bc_type == "throughflow")
        {
            if (bc_type == "throughflow" && ori.coordDir() == 2) {
                Abort(face_parm_prefix + ".type = throughflow is supported on x and y faces only");
            }
            if (bc_type == "inflow") {
                  physical_bc_kind[ori] = ATMSIM_BC::inflow;
                side_bc_kind[ori] = "Inflow";
            } else {
                  physical_bc_kind[ori] = ATMSIM_BC::throughflow;
                side_bc_kind[ori] = "InflowOutflow";
            }

            std::vector<Real> v;
            if (boundary_plane_input_count && m_plane_reader->from_file_velocity()) {
                m_bc_fixed_vals[BoundaryFieldIds::x_vel_bc][ori] = zero_dev;
                m_bc_fixed_vals[BoundaryFieldIds::y_vel_bc][ori] = zero_dev;
                m_bc_fixed_vals[BoundaryFieldIds::z_vel_bc][ori] = zero_dev;
            } else {
                std::string dirichlet_data_path;
                auto file_exists = pp.queryAdd("dirichlet_data_path", dirichlet_data_path);
                std::string profile_spec;
                const bool inflow_profile_given = pp.queryAdd("profile_spec", profile_spec);
                if (inflow_profile_given && file_exists) {
                    Abort(bc_name + ".profile_spec and " + bc_name + ".dirichlet_data_path cannot both be given");
                }
                if (inflow_profile_given) {
                    configure_inflow_profile(bc_name, ori, profile_spec, pp);
                } else if (file_exists) {
                    pp.queryAdd("prim_theta_flag", prim_theta_flag);
                    const bool file_supplies_theta = read_dirichlet_data_file(dirichlet_data_path);
                    m_fixed_file_face[ori] = true;
                    m_theta_from_file[ori] = file_supplies_theta ? (prim_theta_flag ? 2 : 1) : 0;
                } else {
                    pp.getarr("velocity", v, 0, AMREX_SPACEDIM);
                    m_bc_fixed_vals[BoundaryFieldIds::x_vel_bc][ori] = v[0];
                    m_bc_fixed_vals[BoundaryFieldIds::y_vel_bc][ori] = v[1];
                    m_bc_fixed_vals[BoundaryFieldIds::z_vel_bc][ori] = v[2];
                }
            }

            Real inflow_density = zero_dev;
            if (boundary_plane_input_count && m_plane_reader->from_file_density()) {
                m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] = zero_dev;
            } else if (basedensityweighted) {
                m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] = zero_dev;
                if (boundary_plane_input_count && bc_type == "inflow" && ori.coordDir() < 2 &&
                    (m_plane_reader->from_file_theta() || m_plane_reader->from_file_scalar() || m_plane_reader->from_file_q1() ||
                     m_plane_reader->from_file_q2()    || m_plane_reader->from_file_KE()) )
                {
                    Abort("sim.bndry_input_var_names reads a scalar (pottemp, scalar, qv, qc or ke) "
                          "but not density in an basedensityweighted run, where " + face_parm_prefix + ".density "
                          "cannot be given: add density to sim.bndry_input_var_names (and to the "
                          "writer's sim.bndry_output_var_names)");
                }
            } else {
                inflow_density = Real(-1.0);
                pp.queryAdd("density", inflow_density);
                if (inflow_density <= zero_dev) {
                    inflow_density = zero_dev;
                    amrex::Print() << "Using interior values to set conserved vars" << std::endl;
                }
                if (boundary_plane_input_count && bc_type == "inflow" && ori.coordDir() < 2 && inflow_density <= zero_dev &&
                    (m_plane_reader->from_file_theta() || m_plane_reader->from_file_scalar() || m_plane_reader->from_file_q1() ||
                     m_plane_reader->from_file_q2()    || m_plane_reader->from_file_KE()) )
                {
                    Abort("sim.bndry_input_var_names reads a scalar (pottemp, scalar, qv, qc or ke) "
                          "but not density, so " + face_parm_prefix + ".density must be given to convert "
                          "it to conserved form; or add density to sim.bndry_input_var_names "
                          "(and to the writer's sim.bndry_output_var_names)");
                }
                m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] = inflow_density;
            }

            auto assign_boundary_value = [&] (int bccomp, Real value) {
                if (basedensityweighted) {
                    m_bc_fixed_vals[bccomp][ori] = value;
                    m_bc_input_flags[bccomp][ori]  = 1;
                } else {
                    m_bc_fixed_vals[bccomp][ori] = inflow_density*value;
                }
            };

            bool potential_temp_read  = (m_theta_from_file[ori] != 0);
            Real inflow_potential_temp = zero_dev;
            if (boundary_plane_input_count && m_plane_reader->from_file_theta()) {
                m_bc_fixed_vals[BoundaryFieldIds::RhoPotTemp_bc_comp][ori] = zero_dev;
            } else if (!potential_temp_read) {
                if (basedensityweighted) {
                    m_bc_fixed_vals[BoundaryFieldIds::RhoPotTemp_bc_comp][ori] = zero_dev;
                    if (pp.query("pottemp", inflow_potential_temp)) {
                        assign_boundary_value(BoundaryFieldIds::RhoPotTemp_bc_comp, inflow_potential_temp);
                    }
                } else {
                    if (inflow_density > 0) {
                        pp.get("pottemp", inflow_potential_temp);
                    }
                    assign_boundary_value(BoundaryFieldIds::RhoPotTemp_bc_comp, inflow_potential_temp);
                }
            }

            bool suppress_reflections = false;
            pp.queryAdd("suppress_reflections", suppress_reflections);
            m_bc_transparent[ori] = suppress_reflections;

            Real inflow_scalar = zero_dev;
            if (boundary_plane_input_count && m_plane_reader->from_file_scalar()) {
                m_bc_fixed_vals[BoundaryFieldIds::RhoTracer_bc_comp][ori] = zero_dev;
            } else {
                if (pp.query("scalar", inflow_scalar)) {
                    assign_boundary_value(BoundaryFieldIds::RhoTracer_bc_comp, inflow_scalar);
                }
            }

            if (solveConfig.moist_physics_kind != MoistureScheme::None) {
                Real inflow_vapor = Real(-1.0);
                if (boundary_plane_input_count && m_plane_reader->from_file_q1()) {
                    m_bc_fixed_vals[BoundaryFieldIds::RhoMoist1_bc_comp][ori] = zero_dev;
                } else {
                    pp.queryAdd("qv", inflow_vapor);
                    if (inflow_vapor >= zero_dev) {
                        assign_boundary_value(BoundaryFieldIds::RhoMoist1_bc_comp, inflow_vapor);
                    }
                }
                Real inflow_cloud_water = Real(-1.0);
                if (boundary_plane_input_count && m_plane_reader->from_file_q2()) {
                    m_bc_fixed_vals[BoundaryFieldIds::RhoMoist2_bc_comp][ori] = zero_dev;
                } else {
                    pp.queryAdd("qc", inflow_cloud_water);
                    if (inflow_cloud_water >= zero_dev) {
                        assign_boundary_value(BoundaryFieldIds::RhoMoist2_bc_comp, inflow_cloud_water);
                    }
                }
            }

            Real inflow_kinetic_energy = Real(-1.0);
            if (boundary_plane_input_count && m_plane_reader->from_file_KE()) {
                m_bc_fixed_vals[BoundaryFieldIds::RhoTurbEnergy_bc_comp][ori] = zero_dev;
            } else {
                pp.queryAdd("KE", inflow_kinetic_energy);
                if (inflow_kinetic_energy >= zero_dev) {
                    assign_boundary_value(BoundaryFieldIds::RhoTurbEnergy_bc_comp, inflow_kinetic_energy);
                }
            }

            if (basedensityweighted) {
                bool any_given = false;
                for (int n = BoundaryFieldIds::RhoPotTemp_bc_comp; n < NBOUNDARY_max; ++n) {
                    any_given = any_given || (m_bc_input_flags[n][ori] != 0);
                }
                if (any_given) {
                    for (int n = BoundaryFieldIds::RhoTurbEnergy_bc_comp; n < NBOUNDARY_max; ++n) {
                        if (m_bc_input_flags[n][ori] == 0) { assign_boundary_value(n, zero_dev); }
                    }
                }
            }
        }
        else if (bc_type == "noslipwall")
        {
              physical_bc_kind[ori] = ATMSIM_BC::viscous_wall;
            side_bc_kind[ori] = "NoSlipWall";

            std::vector<Real> v;

            if (pp.queryarr("velocity", v, 0, AMREX_SPACEDIM))
            {
                v[ori.coordDir()] = zero_dev;
                m_bc_fixed_vals[BoundaryFieldIds::x_vel_bc][ori] = v[0];
                m_bc_fixed_vals[BoundaryFieldIds::y_vel_bc][ori] = v[1];
                m_bc_fixed_vals[BoundaryFieldIds::z_vel_bc][ori] = v[2];
            }

            const auto parsed = atmsim_boundary_scalar::parse_face_scalars(
                pp, bc_name, atmsim_boundary_scalar::FaceBoundaryKind::Sticky, basedensityweighted);
            if (!parsed.ok()) {
                amrex::Error(parsed.error);
            }
            impose_wall_scalar_bc(BoundaryFieldIds::ConsDensity_bc_comp, parsed.scalars.density);
            impose_wall_scalar_bc(BoundaryFieldIds::RhoPotTemp_bc_comp, parsed.scalars.pottemp);
            impose_wall_scalar_bc(BoundaryFieldIds::RhoMoist1_bc_comp, parsed.scalars.qv);
        }
        else if (bc_type == "slipwall")
        {

              physical_bc_kind[ori] = ATMSIM_BC::inviscid_wall;
            side_bc_kind[ori] = "SlipWall";

            const auto parsed = atmsim_boundary_scalar::parse_face_scalars(
                pp, bc_name, atmsim_boundary_scalar::FaceBoundaryKind::Frictionless, basedensityweighted);
            if (!parsed.ok()) {
                amrex::Error(parsed.error);
            }
            impose_wall_scalar_bc(BoundaryFieldIds::ConsDensity_bc_comp, parsed.scalars.density);
            impose_wall_scalar_bc(BoundaryFieldIds::RhoPotTemp_bc_comp, parsed.scalars.pottemp);
        }
        else if (bc_type == "sfc_layer")
        {
              physical_bc_kind[ori] = ATMSIM_BC::sfc_layer;
            side_bc_kind[ori] = "sfc_layer";
        }
        else
        {
            physical_bc_kind[ori] = ATMSIM_BC::undefined;
        }

        if (geom[0].isPeriodic(ori.coordDir())) {
            side_bc_kind[ori] = "Periodic";
            if (physical_bc_kind[ori] == ATMSIM_BC::undefined)
            {
                physical_bc_kind[ori] = ATMSIM_BC::periodic;
            } else {
                Abort("Wrong BC type for periodic boundary");
            }
        }

        if (physical_bc_kind[ori] == ATMSIM_BC::undefined)
        {
             if (solveConfig.use_file_driven_bcs && ori.coordDir() < 2) {
                 Print() << "We are using real bc's so don't need to set lateral bc's" << std::endl;
             } else {
                 Print() << "BC Type specified for face " << bc_name << " is " << face_kind_input << std::endl;
                 Abort("This BC type is unknown");
             }
        }
    };

    f("xlo", Orientation(Direction::x,Orientation::low));
    f("xhi", Orientation(Direction::x,Orientation::high));
    f("ylo", Orientation(Direction::y,Orientation::low));
    f("yhi", Orientation(Direction::y,Orientation::high));
    f("zlo", Orientation(Direction::z,Orientation::low));
    f("zhi", Orientation(Direction::z,Orientation::high));

    if (geom[0].isPeriodic(2) && solveConfig.gravity != Real(0)) {
        Abort("A domain that is periodic in z needs sim.apply_gravity = false: the hydrostatic "
              "base state cannot be periodic in z");
    }

    if (geom[0].isPeriodic(2) && solveConfig.z_periodic_mesh_ok()) {
        for (int lev = 0; lev <= max_level; ++lev) {
            if (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving &&
                solveConfig.stepping_scheme[lev] != IntegratorKind::RK3_NoSubcycle) {
                Abort("A fully compressible level that is periodic in z needs "
                      "sim.stepping_scheme = RK3_NoSubcycle; level " +
                      std::to_string(lev) + " uses " +
                      amrex::getEnumNameString(solveConfig.stepping_scheme[lev]));
            }
        }
    }
}

void ATMSIM::setup_domain_boundaries ()
{
    bool prim_theta_flag  = true;
    bool surface_layer_used = false;

    setup_physical_boundaries(prim_theta_flag);

    bool surface_layer_on_other_faces = false;
    for (OrientationIter oit; oit; ++oit) {
        const Orientation ori = oit();
        const bool on_bottom_face = (ori.coordDir() == static_cast<int>(Direction::z) &&
                             ori.faceDir() == Orientation::low);
        if (!on_bottom_face && physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) {
            surface_layer_on_other_faces = true;
            break;
        }
    }

    if (surface_layer_on_other_faces) {
        for (int lev = 0; lev <= max_level; ++lev) {
            const auto& turbulence_settings = solveConfig.turbSettings[lev];
            if (turbulence_settings.large_eddy_model  == SubgridType::SubgridTke ||
                turbulence_settings.rans_model != ClosureType::None ||
                turbulence_settings.pbl_scheme  != LayerScheme::None) {
                Abort("SubgridTke LES, RANS, and PBL models (including LEGACY_CLOSURE_PBL) support "
                      "SurfaceBoundary only at zlo. Remove non-zlo sfc_layer boundaries "
                      "or select StrainEddy LES.");
            }
        }
    }

    if (solveConfig.terrain_mode == TerrainKind::EB) {
        const bool zlo_is_surface_layer =
            (physical_bc_kind[Orientation(Direction::z,Orientation::low)] == ATMSIM_BC::sfc_layer);
        const bool eb_sfc_layer =
            (solveConfig.ebSettings.eb_wall_condition == EBWallCondition::SurfaceBoundary);
        if (surface_layer_on_other_faces) {
            Abort("sim.terrain_mode = EB supports a surface layer only at zlo "
                  "(applied on the EB surface): remove the non-zlo sfc_layer boundaries");
        }
        if (zlo_is_surface_layer && !eb_sfc_layer) {
            Abort("sim.terrain_mode = EB with zlo.type = sfc_layer requires "
                  "sim.eb_wall_condition = SurfaceBoundary (the default is NoSlipWall)");
        }
    }

    {
        const std::string& zlo_boundary_name = side_bc_kind[Orientation(2,Orientation::low)];
        bool projection_active = false;
        for (int lev = 0; lev <= max_level; ++lev) {
            if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving ||
                solveConfig.enforce_initial_divergence_free[lev] == 1) {
                projection_active = true;
            }
        }
        if (projection_active && (zlo_boundary_name == "Outflow" || zlo_boundary_name == "Open")) {
            Abort("zlo.type = " + zlo_boundary_name + " is not supported with a projection (sim.compressibility_mode "
                  "BaseDensityWeighted or BasePressureWeighted, or sim.enforce_initial_divergence_free = 1)");
        }
    }

    bool turb_k_dirichlet_active = (solveConfig.turbSettings[max_level].rans_model == ClosureType::tkeTransport &&
                     solveConfig.turbSettings[max_level].k_fixed_value_bc == true);
    if (turb_k_dirichlet_active) {
        for (int lev = 0; lev < max_level; ++lev) {
            if (solveConfig.turbSettings[lev].rans_model != ClosureType::tkeTransport) {
                Error("If using one-eqn RANS, all levels must be RANS for now");
            }
        }
        if (physical_bc_kind[Orientation(Direction::z,Orientation::low)] != ATMSIM_BC::sfc_layer) {
            Error("sim.k_fixed_value_bc = true requires zlo.type = sfc_layer: the wall value "
                  "of k (Axell & Liungman Eq. 16) is computed by the surface layer model");
        }
        Print() << "Using dirichlet wall value for the k equation (held in the first cell)" << std::endl;
    }

    for (int lev = 0; lev <= max_level; ++lev) {
        if (solveConfig.turbSettings[lev].rans_shear_scheme == ReynoldsShearStencil::log_profile &&
            physical_bc_kind[Orientation(Direction::z,Orientation::low)] != ATMSIM_BC::sfc_layer) {
            Error("sim.rans_shear_scheme = log_profile requires zlo.type = sfc_layer: the stencil "
                  "uses the rough_len length of the surface layer (level " + std::to_string(lev) + ")");
        }
    }

    for (int lev = 0; lev <= max_level; ++lev) {
        if (solveConfig.turbSettings[lev].rans_model == ClosureType::tkeTransport &&
            !solveConfig.turbSettings[lev].k_fixed_value_bc &&
            physical_bc_kind[Orientation(Direction::z,Orientation::low)] == ATMSIM_BC::sfc_layer) {
            Warning("sim.rans_model = tkeTransport with zlo.type = sfc_layer but sim.k_fixed_value_bc = false: "
                    "near-wall TKE will be about half the Axell & Liungman equilibrium value; "
                    "set sim.k_fixed_value_bc = true");
        }
    }

    {
        domain_bc_records.resize(AMREX_SPACEDIM+NBOUNDARY_max);
        domain_bc_records_d.resize(AMREX_SPACEDIM+NBOUNDARY_max);

        for (OrientationIter oit; oit; ++oit) {
            Orientation ori = oit();
            int dir = ori.coordDir();
            Orientation::Side side = ori.faceDir();
            auto const bct = physical_bc_kind[ori];

            auto set_velocity_bc = [&] (int vel_comp, int bc_type)
            {
                if (side == Orientation::low) {
                    domain_bc_records[BoundaryFieldIds::x_vel_bc+vel_comp].setLo(dir, bc_type);
                } else {
                    domain_bc_records[BoundaryFieldIds::x_vel_bc+vel_comp].setHi(dir, bc_type);
                }
            };

            if ( bct == ATMSIM_BC::symmetry )
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::reflect_even);
                }
                set_velocity_bc(dir, AtmSimBCType::reflect_odd);
            }
            else if (bct == ATMSIM_BC::outflow or bct == ATMSIM_BC::high_order_outflow )
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::foextrap);
                }
                if (solveConfig.compressibility_mode[0] == CompressionMode::DensityEvolving) {
                    set_velocity_bc(dir, AtmSimBCType::neumann_int);
                }
            }
            else if (bct == ATMSIM_BC::open)
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::open);
                }
            }
            else if (bct == ATMSIM_BC::inflow)
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::ext_dir);
                    if (boundary_plane_input_count && dir < 2 && m_plane_reader->from_file_velocity()) {
                        set_velocity_bc(i, AtmSimBCType::ext_dir_from_input);
                    }
                }
            }
            else if (bct == ATMSIM_BC::throughflow)
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::ext_dir_flow_aware);
                }
            }
            else if (bct == ATMSIM_BC::viscous_wall)
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::ext_dir);
                }
            }
            else if (bct == ATMSIM_BC::inviscid_wall)
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::foextrap);
                }
                set_velocity_bc(dir, AtmSimBCType::ext_dir);
            }
            else if (bct == ATMSIM_BC::periodic)
            {
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::int_dir);
                }
            }
            else if ( bct == ATMSIM_BC::sfc_layer )
            {
                surface_layer_used = true;
                for (int i = 0; i < AMREX_SPACEDIM; i++) {
                    set_velocity_bc(i, AtmSimBCType::hoextrap);
                }
                set_velocity_bc(dir, AtmSimBCType::ext_dir);
            }
        }
    }

    {
        const std::pair<ATMSIM_BC, int> uniform_scalar_bcs[] = {
            {ATMSIM_BC::symmetry,           AtmSimBCType::reflect_even},
            {ATMSIM_BC::outflow,            AtmSimBCType::foextrap},
            {ATMSIM_BC::high_order_outflow, AtmSimBCType::hoextrap},
            {ATMSIM_BC::open,               AtmSimBCType::open},
            {ATMSIM_BC::periodic,           AtmSimBCType::int_dir},
            {ATMSIM_BC::sfc_layer,          AtmSimBCType::foextrap},
        };

        auto wall_scalar_bc_type = [this] (int edge_comp, Orientation ori) {
            return atmsim_boundary_scalar::intent_to_logical_bc(
                m_scalar_wall_policy[edge_comp][ori]);
        };

        for (OrientationIter oit; oit; ++oit) {
            Orientation ori = oit();
            int dir = ori.coordDir();
            Orientation::Side side = ori.faceDir();
            auto const bct = physical_bc_kind[ori];
            int uniform_bc_type = AtmSimBCType::bogus;
            for (const auto& entry : uniform_scalar_bcs) {
                if (entry.first == bct) { uniform_bc_type = entry.second; }
            }
            if (uniform_bc_type != AtmSimBCType::bogus)
            {
                if (side == Orientation::low) {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, uniform_bc_type);
                    }
                } else {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, uniform_bc_type);
                    }
                }
            }
            else if ( bct == ATMSIM_BC::viscous_wall )
            {
                if (side == Orientation::low) {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::foextrap);
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, wall_scalar_bc_type(BoundaryFieldIds::state_bc+i, ori));
                    }
                } else {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::foextrap);
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, wall_scalar_bc_type(BoundaryFieldIds::state_bc+i, ori));
                    }
                }
            }
            else if (bct == ATMSIM_BC::inviscid_wall)
            {
                if (side == Orientation::low) {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::foextrap);
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, wall_scalar_bc_type(BoundaryFieldIds::state_bc+i, ori));
                    }
                } else {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::foextrap);
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, wall_scalar_bc_type(BoundaryFieldIds::state_bc+i, ori));
                    }
                }
            }
            else if (bct == ATMSIM_BC::inflow)
            {
                if (side == Orientation::low) {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::ext_dir);
                        if ((BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoPotTemp_bc_comp) && (m_theta_from_file[ori] != 0))
                        {
                            if (m_theta_from_file[ori] == 2) domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::ext_dir_primitive);
                        }
                        else if (boundary_plane_input_count && dir < 2 && (
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::ConsDensity_bc_comp)       && m_plane_reader->from_file_density()) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoPotTemp_bc_comp)  && m_plane_reader->from_file_theta()  ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoTurbEnergy_bc_comp)     && m_plane_reader->from_file_KE()     ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoTracer_bc_comp) && m_plane_reader->from_file_scalar() ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoMoist1_bc_comp)     && m_plane_reader->from_file_q1()     ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoMoist2_bc_comp)     && m_plane_reader->from_file_q2()     )) )
                        {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::ext_dir_from_input);
                        }
                        else if (m_bc_input_flags[BoundaryFieldIds::state_bc+i][ori]) {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::ext_dir_primitive);
                        }
                        else if (m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] == 0) {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::foextrap);
                        }
                    }
                    if (m_bc_transparent[ori]) {
                        domain_bc_records[BoundaryFieldIds::RhoPotTemp_bc_comp].setLo(dir, AtmSimBCType::foextrap);
                    }
                } else {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::ext_dir);
                        if ((BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoPotTemp_bc_comp) && (m_theta_from_file[ori] != 0))
                        {
                            if (m_theta_from_file[ori] == 2) domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::ext_dir_primitive);
                        }
                        else if (boundary_plane_input_count && dir < 2 && (
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::ConsDensity_bc_comp)       && m_plane_reader->from_file_density()) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoPotTemp_bc_comp)  && m_plane_reader->from_file_theta()  ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoTurbEnergy_bc_comp)     && m_plane_reader->from_file_KE()     ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoTracer_bc_comp) && m_plane_reader->from_file_scalar() ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoMoist1_bc_comp)     && m_plane_reader->from_file_q1()     ) ||
                           ( (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoMoist2_bc_comp)     && m_plane_reader->from_file_q2()     )
                           ) )
                        {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::ext_dir_from_input);
                        }
                        else if (m_bc_input_flags[BoundaryFieldIds::state_bc+i][ori]) {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::ext_dir_primitive);
                        }
                        else if (m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] == 0) {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::foextrap);
                        }
                    }
                    if (m_bc_transparent[ori]) {
                        domain_bc_records[BoundaryFieldIds::RhoPotTemp_bc_comp].setHi(dir, AtmSimBCType::foextrap);
                    }
                }
            }
            else if (bct == ATMSIM_BC::throughflow )
            {
                if (side == Orientation::low) {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::ext_dir_flow_aware);
                        const bool pot_temp_src = (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoPotTemp_bc_comp) && (m_theta_from_file[ori] != 0);
                        if (m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] == 0 && !m_bc_input_flags[BoundaryFieldIds::state_bc+i][ori] && !pot_temp_src) {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setLo(dir, AtmSimBCType::foextrap);
                        }
                    }
                } else {
                    for (int i = 0; i < NBOUNDARY_max; i++) {
                        domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::ext_dir_flow_aware);
                        const bool pot_temp_src = (BoundaryFieldIds::state_bc+i == BoundaryFieldIds::RhoPotTemp_bc_comp) && (m_theta_from_file[ori] != 0);
                        if (m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori] == 0 && !m_bc_input_flags[BoundaryFieldIds::state_bc+i][ori] && !pot_temp_src) {
                            domain_bc_records[BoundaryFieldIds::state_bc+i].setHi(dir, AtmSimBCType::foextrap);
                        }
                    }
                }
            }
        }
    }

    for (OrientationIter oit; oit; ++oit) {
        const Orientation ori = oit();
        const auto& prof = m_inlet_profiles[ori];
        if (!prof.active) { continue; }
        const int dir = ori.coordDir();
        const int t = (physical_bc_kind[ori] == ATMSIM_BC::throughflow) ? AtmSimBCType::ext_dir_flow_aware
                                                                    : AtmSimBCType::ext_dir;
        auto prescribe = [&] (int bc_var_index) {
            if (ori.isLow()) { domain_bc_records[bc_var_index].setLo(dir, t); }
            else             { domain_bc_records[bc_var_index].setHi(dir, t); }
        };
        if (prof.has_potential_temp) { prescribe(BoundaryFieldIds::RhoPotTemp_bc_comp); }
        if (prof.has_turb_kinetic)   { prescribe(BoundaryFieldIds::RhoTurbEnergy_bc_comp); }
    }

    for (OrientationIter oit; oit; ++oit) {
        const Orientation ori = oit();
        const int pseudo_incomp_inflow_mode = theta_inflow_face_index(ori);
        if (pseudo_incomp_inflow_mode == 0) { continue; }
        const int t = (pseudo_incomp_inflow_mode == 1) ? AtmSimBCType::ext_dir : AtmSimBCType::ext_dir_flow_aware;
        if (ori.isLow()) { domain_bc_records[BoundaryFieldIds::ConsDensity_bc_comp].setLo(ori.coordDir(), t); }
        else             { domain_bc_records[BoundaryFieldIds::ConsDensity_bc_comp].setHi(ori.coordDir(), t); }
    }

    const BCRec* edge_rec_ptr = domain_bc_records.data();
    Vector<int> cell_centered_comp_ids = {BoundaryFieldIds::RhoPotTemp_bc_comp, BoundaryFieldIds::RhoTurbEnergy_bc_comp};
    Vector<std::string> cell_centered_comp_labels = {"PotTemp", "KE"};
    const int nq = solveConfig.diffusionSettings.n_wet_vars +
                   solveConfig.diffusionSettings.nonmoist_species_count;
    for (int q = 0; q < nq; ++q) {
        if (solveConfig.moist_physics_kind == MoistureScheme::SBM && q > 0) { continue; }
        if (!solveConfig.diffusionSettings.is_implicit_species(RhoMoist1_comp + q)) { continue; }
        cell_centered_comp_ids.push_back(conserved_to_bc_comp(RhoMoist1_comp + q));
        cell_centered_comp_labels.push_back("Q" + std::to_string(q + 1));
    }
    for (int icomp(0); icomp < cell_centered_comp_ids.size(); ++icomp) {
        int edge_comp = cell_centered_comp_ids[icomp];
        bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
        bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
        bool neumann_bottom  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::neumann);
        bool neumann_top  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::neumann);
        if ( (!first_order_extrap_bottom && !neumann_bottom && !surface_layer_used) ||
             (!first_order_extrap_top && !neumann_top) ) {
            Print() << "WARNING: Selected BCs for " << cell_centered_comp_labels[icomp]
                    << " are not supported with implicit diffusion. "
                    << (edge_comp >= BoundaryFieldIds::RhoMoist1_bc_comp
                        ? "All host-carried_flag humidity_in species fall back to explicit diffusion."
                        : "Turning off implicit diffusion for this component.") << "\n";
            if (edge_comp == BoundaryFieldIds::RhoPotTemp_bc_comp) { solveConfig.implicit_thermal_mixing  = false; }
            if (edge_comp == BoundaryFieldIds::RhoTurbEnergy_bc_comp)    { solveConfig.implicit_ke_mixing       = false; }
            if (edge_comp >= BoundaryFieldIds::RhoMoist1_bc_comp)    { solveConfig.implicit_moisture_mixing = false; }
        }
    }
    Vector<int> velocity_comp_ids = {BoundaryFieldIds::x_vel_bc, BoundaryFieldIds::y_vel_bc};
    Vector<std::string> velocity_comp_labels = {"xvel", "yvel"};
    for (int icomp(0); icomp < velocity_comp_ids.size(); ++icomp) {
        int edge_comp = velocity_comp_ids[icomp];
        bool dirichlet_on_zlo  = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir ||
                                edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::ext_dir_primitive);
        bool dirichlet_on_zhi  = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir ||
                                edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::ext_dir_primitive);
        bool first_order_extrap_bottom = (edge_rec_ptr[edge_comp].lo(2) == AtmSimBCType::foextrap);
        bool first_order_extrap_top = (edge_rec_ptr[edge_comp].hi(2) == AtmSimBCType::foextrap);
        if ( (!first_order_extrap_bottom && !dirichlet_on_zlo && !surface_layer_used) ||
             (!first_order_extrap_top && !dirichlet_on_zhi) ) {
            Print() << "WARNING: Selected BCs for " << velocity_comp_labels[icomp] << " are not supported with implicit diffusion. Turning off implicit diffusion for this component." << "\n";
            solveConfig.implicit_momentum_mixing  = false;
        }
    }

    {
        ParmParse surface_layer_parser(input_namespace);
        std::string stability_function_kind = "businger_dyer";
        surface_layer_parser.query("most.stability_function_kind", stability_function_kind);
        if (stability_function_kind != "businger_dyer" && stability_function_kind != "qnse") {
            amrex::Abort(input_namespace + ".most.stability_function_kind must be businger_dyer or qnse, not " +
                         stability_function_kind);
        }
        const bool most_on_immersed_walls =
            (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
             solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) &&
            solveConfig.immersed_use_most &&
            (solveConfig.immersed_stability_correction || solveConfig.immersed_fraction_stress);
        int count_surface_layer_faces = 0;
        for (OrientationIter oit; oit; ++oit) {
            if (physical_bc_kind[oit()] == ATMSIM_BC::sfc_layer) { ++count_surface_layer_faces; }
        }
        const bool zlo_reads_plain_inputs =
            physical_bc_kind[Orientation::zlo()] == ATMSIM_BC::sfc_layer &&
            (count_surface_layer_faces == 1 || surface_layer_inputs_given(input_namespace));
        for (int lev = 0; lev <= max_level; ++lev) {
            const auto& tc = solveConfig.turbSettings[lev];
            if (tc.pbl_scheme != LayerScheme::MRF && tc.pbl_scheme != LayerScheme::YSU) { continue; }
            const bool use_qnse_stability = (stability_function_kind == "qnse");
            if (tc.enable_qnse_stability_fns != use_qnse_stability) {
                amrex::Warning("Level " + std::to_string(lev) + ": sim.enable_qnse_stability_fns = " +
                               (tc.enable_qnse_stability_fns ? "true" : "false") + " (the " +
                               std::string(amrex::getEnumNameString(tc.pbl_scheme)) +
                               " scheme's stable functions) while " + input_namespace +
                               ".most.stability_function_kind = " + stability_function_kind +
                               " (the surface layer's): the PBL profile and the surface fluxes use "
                               "different stable functions");
            } else if (use_qnse_stability) {
                const char* keys[4] = {"qnse_stab_a_mom", "qnse_stab_b_mom", "qnse_stab_a_heat", "qnse_stab_b_heat"};
                const Real pbl[4] = {tc.qnse_stab_a_mom, tc.qnse_stab_b_mom, tc.qnse_stab_a_heat, tc.qnse_stab_b_heat};
                Real sl[4] = {Real(2.5), Real(0.2), Real(2.5), Real(0.2)};
                for (int n = 0; n < 4; ++n) {
                    surface_layer_parser.query((std::string("most.") + keys[n]).c_str(), sl[n]);
                    if (sl[n] != pbl[n]) {
                        amrex::Warning("Level " + std::to_string(lev) + ": " + input_namespace + ".most." + keys[n] +
                                       " = " + std::to_string(sl[n]) + " (surface layer) differs from " +
                                       input_namespace + "." + keys[n] + " = " + std::to_string(pbl[n]) + " (" +
                                       std::string(amrex::getEnumNameString(tc.pbl_scheme)) + " scheme)");
                    }
                }
            }
        }
        if (stability_function_kind == "qnse" && !zlo_reads_plain_inputs && !most_on_immersed_walls) {
            amrex::Abort(input_namespace + ".most.stability_function_kind = qnse is read by nothing in this run: "
                         "it needs a sfc_layer boundary on the low z face that reads the "
                         "unqualified " + input_namespace + ".most.* inputs (a side face reads " +
                         input_namespace + ".<face>.most.stability_function_kind), or an immersed_somewhere wall law with "
                         "stability functions (sim.immersed_stability_correction = true, or "
                         "sim.if_wall_form = fractional_wall_stress)");
        }
    }

    setup_sbm_domain_bcs();

    Gpu::copy(Gpu::hostToDevice, domain_bc_records.begin(), domain_bc_records.end(), domain_bc_records_d.begin());
}

bool ATMSIM::read_dirichlet_data_file (const std::string input_file)
{
    Print() << "dirichlet_input file location : " << input_file << std::endl;
    std::ifstream dirichlet_file_stream(input_file);
    if (!dirichlet_file_stream.is_open()) {
        amrex::Abort("Error opening the dirichlet_input file.\n");
    }

    Print() << "Successfully opened the dirichlet_input file. Now reading... " << std::endl;
    std::string line;

    Vector<Real> height_samples, x_velocity_samples, y_velocity_samples, z_velocity_samples, potential_temp_samples;

    const int  klo  = geom[0].Domain().smallEnd()[2];
    const int  khi  = geom[0].Domain().bigEnd()[2];
    const Real z_bottom = level_heights_stag[0][klo];
    const Real ztop_val = level_heights_stag[0][khi+1];

    Real unset_potential_temp = -Real(300.0);
    bool potential_temp_read{false};

    height_samples.push_back(z_bottom);
    x_velocity_samples.push_back(zero);
    y_velocity_samples.push_back(zero);
    z_velocity_samples.push_back(zero);
    potential_temp_samples.push_back(unset_potential_temp);

    Real z, u, v, w, th;
    while(std::getline(dirichlet_file_stream, line)) {
        std::istringstream z_line_stream(line);

        Vector<Real> row_values;
        Real token_value;
        while (z_line_stream >> token_value) {
            row_values.push_back(token_value);
        }
        if ((row_values.size() != 4) && (row_values.size() != 5)) {
            Abort("Unknown inflow file format!");
        }
        z = row_values[0];
        u = row_values[1];
        v = row_values[2];
        w = row_values[3];

        if (row_values.size() == 4) {
            if (z == z_bottom) {
                x_velocity_samples[0] = u;
                y_velocity_samples[0] = v;
                z_velocity_samples[0] = w;
            } else {
                AMREX_ALWAYS_ASSERT(z > height_samples[height_samples.size()-1]);
                height_samples.push_back(z);
                x_velocity_samples.push_back(u);
                y_velocity_samples.push_back(v);
                z_velocity_samples.push_back(w);
                if (z >= ztop_val) break;
            }
        } else if (row_values.size() == 5) {
            potential_temp_read = true;
            th = row_values[4];
            if (z == z_bottom) {
                x_velocity_samples[0]  = u;
                y_velocity_samples[0]  = v;
                z_velocity_samples[0]  = w;
                potential_temp_samples[0] = th;
            } else {
                AMREX_ALWAYS_ASSERT(z > height_samples[height_samples.size()-1]);
                height_samples.push_back(z);
                x_velocity_samples.push_back(u);
                y_velocity_samples.push_back(v);
                z_velocity_samples.push_back(w);
                potential_temp_samples.push_back(th);
                if (z >= ztop_val) break;
            }
        } else {
            Abort("Unknown inflow file format!");
        }
    }

    if (potential_temp_read) {
        if (potential_temp_samples[0] == unset_potential_temp) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE((potential_temp_samples.size() > 2) && (height_samples.size() > 2),
                "Need at least 3 pottemp profile points to extrapolate surface pottemp");
            Real slope = (potential_temp_samples[2] - potential_temp_samples[1]) / (height_samples[2] - height_samples[1]);
            Real dz    = height_samples[0] - height_samples[1];
            potential_temp_samples[0] = slope * dz + potential_temp_samples[1];
        }
    }

    amrex::Print() << "Successfully read and interpolated the dirichlet_input file..." << std::endl;
    dirichlet_file_stream.close();

    for (int lev = 0; lev <= max_level; lev++) {

        const int Nz  = geom[lev].Domain().size()[2];

        Vector<Real> cell_center_heights(Nz  );
        Vector<Real> znd_inp_vec(Nz+1);
        Vector<Real> x_velocity_profile(Nz  ); xvel_bc_buf[lev].resize(Nz  ,zero);
        Vector<Real> y_velocity_profile(Nz  ); yvel_bc_buf[lev].resize(Nz  ,zero);
        Vector<Real> z_velocity_profile(Nz+1); zvel_bc_buf[lev].resize(Nz+1,zero);
        Vector<Real> potential_temp_profile;
        if (potential_temp_read) {
            potential_temp_profile.resize(Nz);
            th_bc_list[lev].resize(Nz, zero);
        }

        const int NumInputLevels = height_samples.size();
        for (int k(0); k<Nz; ++k) {
            cell_center_heights[k] = half_value * (level_heights_stag[lev][k] + level_heights_stag[lev][k+1]);
            znd_inp_vec[k] = level_heights_stag[lev][k];
            x_velocity_profile[k]   = lerp_1d(height_samples.dataPtr(), x_velocity_samples.dataPtr(), cell_center_heights[k], NumInputLevels);
            y_velocity_profile[k]   = lerp_1d(height_samples.dataPtr(), y_velocity_samples.dataPtr(), cell_center_heights[k], NumInputLevels);
            z_velocity_profile[k]   = lerp_1d(height_samples.dataPtr(), z_velocity_samples.dataPtr(), znd_inp_vec[k], NumInputLevels);
            if (potential_temp_read) {
                potential_temp_profile[k] = lerp_1d(height_samples.dataPtr(), potential_temp_samples.dataPtr(), cell_center_heights[k], NumInputLevels);
            }
        }
        znd_inp_vec[Nz] = ztop_val;
        z_velocity_profile[Nz]   = lerp_1d(height_samples.dataPtr(), z_velocity_samples.dataPtr(), ztop_val, NumInputLevels);

        Gpu::copy(Gpu::hostToDevice, x_velocity_profile.begin(), x_velocity_profile.end(), xvel_bc_buf[lev].begin());
        Gpu::copy(Gpu::hostToDevice, y_velocity_profile.begin(), y_velocity_profile.end(), yvel_bc_buf[lev].begin());
        Gpu::copy(Gpu::hostToDevice, z_velocity_profile.begin(), z_velocity_profile.end(), zvel_bc_buf[lev].begin());
        if (potential_temp_read) {
           Gpu::copy(Gpu::hostToDevice, potential_temp_profile.begin(), potential_temp_profile.end(), th_bc_list[lev].begin());
        }

    }
    return potential_temp_read;
}

void
ATMSIM::configure_inflow_profile (const std::string& bc_name, Orientation ori,
                          const std::string& kind, ParmParse& pp)
{
    if (ori.coordDir() == 2) {
        Abort(bc_name + ".profile_spec is only allowed on the lateral faces");
    }
    if (boundary_plane_input_count) {
        Abort(bc_name + ".profile_spec cannot be combined with sim.boundary_plane_input_count");
    }

    InflowTable& prof = m_inlet_profiles[ori];
    if (kind == "log_profile") {
        InflowWallModel ll;
        ParmParse log_law_parser("inflow_log_law");
        log_law_parser.get("speed", ll.speed);
        log_law_parser.queryAdd("height", ll.height);
        log_law_parser.queryAdd("direction", ll.direction);
        ParmParse pp_atmsim("sim");
        pp_atmsim.query("most.z0", ll.z0);
        log_law_parser.queryAdd("z0", ll.z0);
        log_law_parser.queryAdd("speed_cap", ll.speed_cap);
        log_law_parser.queryAdd("tke_height_scale", ll.tke_height_scale);
        ll.turb_visc_coeff_base = solveConfig.turbSettings[0].turb_visc_coeff_base;
        const Real ztop_val = geom[0].ProbHi(2) - geom[0].ProbLo(2);
        const std::string err = build_wall_model_profile(ll, ztop_val, prof);
        if (!err.empty()) {
            Abort(bc_name + ".profile_spec = log_profile: " + err);
        }
    } else if (kind == "file") {
        std::string fname;
        pp.get("inflow_profile_file", fname);
        load_inflow_table_file(fname, prof);
    } else {
        Abort(bc_name + ".profile_spec must be log_profile or file, not '" + kind + "'");
    }
    prof.push_profile_to_gpu();

    Print() << bc_name << ": terrain-following inflow profile from " << prof.source
            << " (" << prof.z.size() << " heights, u v"
            << (prof.has_potential_temp ? " T" : "") << (prof.has_turb_kinetic ? " tke" : "") << ")" << std::endl;

    if (restart_chkfile.empty() &&
        solveConfig.startup_mode == InitialSource::Sounding_File &&
        SolverSettings::grid_kind == MeshType::VaryingSpacing)
    {
        if (!sounding_profile_data.wind_relative_to_terrain) {
            Warning(bc_name + ".profile_spec applies the wind above the local ground, but the input snd_profile "
                    "starts the interior at physical heights; set sim.input_sounding_wind_above_ground = true "
                    "to start it the same way");
        }
        if (prof.has_potential_temp && !sounding_profile_data.theta_relative_to_terrain) {
            Warning(bc_name + ".profile_spec applies T above the local ground, but the input snd_profile "
                    "starts pottemp at physical heights; set sim.input_sounding_theta_above_ground = true "
                    "to start it the same way");
        }
    }
}

int
ATMSIM::theta_inflow_face_index (const Orientation& ori) const
{
    bool any_level_pseudo_incomp = false;
    for (int lev = 0; lev <= max_level; ++lev) {
        any_level_pseudo_incomp = any_level_pseudo_incomp || (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted);
    }
    if (!any_level_pseudo_incomp || ori.coordDir() == 2 || m_inlet_profiles[ori].active) { return 0; }
    const bool inflow  = (physical_bc_kind[ori] == ATMSIM_BC::inflow);
    const bool face_is_inflow_outflow = (physical_bc_kind[ori] == ATMSIM_BC::throughflow);
    if (!inflow && !face_is_inflow_outflow) { return 0; }
    const bool theta_prescribed  = (m_bc_input_flags[BoundaryFieldIds::RhoPotTemp_bc_comp][ori] != 0);
    const bool theta_from_file_face = (m_theta_from_file[ori] == 2);
    if (!theta_prescribed && !theta_from_file_face) { return 0; }
    return inflow ? 1 : 2;
}
