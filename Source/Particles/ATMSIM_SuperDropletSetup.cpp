#include <random>
#include <limits>
#include <cmath>
#include <string>
#include "AtmSim_NumConst.H"
#include "ATMSIM_CloudDropPC.H"


using namespace amrex;
using namespace CloudDropPCDefn;

void CloudDropPC::register_droplet_fields ()
{
    BL_PROFILE("CloudDropPC::add_superdroplets_attributes()");
    const bool communicate_this_comp = true;
    for (int i = 0; i < DropIntSoA_RT::ncomps; i++) {
        AddIntComp(communicate_this_comp);
    }
    Print() << "CloudDropPC(" << m_name << "): added " << DropIntSoA_RT::ncomps << " int-type attribute(s).\n";
    int count(0);
    for (int i = 0; i < DropRealSoA_RT::ncomps; i++) {
        AddRealComp(communicate_this_comp);
        count++;
    }
    for (int i = 0; i < m_num_aerosol_kinds; i++) {
        AddRealComp(communicate_this_comp);
        count++;
    }
    for (int i = 0; i < m_num_kinds; i++) {
        AddRealComp(communicate_this_comp);
        count++;
    }
    for (int i = 0; i < DropIceSoA_RT::ncomps; i++) {
        AddRealComp(communicate_this_comp);
        count++;
    }
    Print() << "CloudDropPC(" << m_name << "): added " << count << " real-type attribute(s).\n";
    return;
}

void CloudDropPC::loadParams (const double a_step_size)
{
    BL_PROFILE("CloudDropPC::loadParams");
    ParmParse pp(m_name);

    m_scale_with_density = false;
    m_nucleation_enabled = false;
    m_use_imposed_velocity = false;
    m_imposed_vertical_velocity = 0.0;
    m_wall_normal_scheme = DropNormalScheme::linear;
    m_wall_tangential_scheme = DropTangentialScheme::ext_dir;
    m_advection_scheme = DropTimeStepper::explicit_euler;
    m_distribution_bin_count = 100;
    m_smoothing_width_base = Real(0.62);
    m_random_cell_placement = true;
    m_deactivation_threshold = Real(0.01);
    m_keep_inactive_drops = false;

    m_newton_relative_tolerance = Real(1.0e-6);
#ifdef AMREX_USE_FLOAT
    m_newton_absolute_tolerance = Real(0.0);
#else
    m_newton_absolute_tolerance = Real(1.0e-99);
#endif
    m_newton_step_tolerance = Real(1.0e-12);
    m_newton_max_iterations = 10;

    m_mass_change_courant_limit = Real(1000.0);
    m_mass_change_integrator = DropMassStepScheme::BE;

    m_ventilation_enabled = false;
    m_ventilation_alpha1 = Real(6.954e7);
    m_ventilation_beta1  = Real(1.963);
    m_ventilation_alpha2 = Real(1.069e3);
    m_ventilation_beta2  = Real(0.702);
    m_ventilation_cap   = Real(20.0);

    m_report_unconverged = false;
    m_mass_change_output_path = "unconverged_superdroplets.log";

    const Geometry& geom = m_gdb->Geom(0);
    const auto plo = geom.ProbLoArray();
    const auto phi = geom.ProbHiArray();
    m_replenish_xmin = plo[0];
    m_replenish_xmax = phi[0];
    m_replenish_ymin = plo[1];
    m_replenish_ymax = phi[1];
    m_replenish_zmin = plo[2];
    m_replenish_zmax = phi[2];

    std::string coagulation_kernel_label = "";

    m_collision_kernel = DropMergeKernelKind::gravity_collision_kernel;
    coagulation_kernel_label = "gravity_collision_kernel";
    m_ice_aggregation_efficiency = amrex::Real(0.1);
    m_brownian_collision_enabled = false;
    m_relative_velocity_mode = CloudDropRelativeVelocityType::term_fall_vel;
    m_terminal_velocity_water = CloudDropTerminalVelocityType::DragRegimeRain;
    m_terminal_velocity_ice = CloudDropTerminalVelocityType::IceCrystalFall;

    pp.queryAdd("density_scaling", m_scale_with_density);
    pp.queryAdd("nucleate_particles", m_nucleation_enabled);
    pp.queryAdd("use_imposed_w", m_use_imposed_velocity);
    pp.queryAdd("imposed_w", m_imposed_vertical_velocity);
    {
        std::string wall_normal_scheme_name = "linear";
        pp.queryAdd("wall_normal_interp", wall_normal_scheme_name);
        if (!DropAdvection::parseNormalScheme(wall_normal_scheme_name, m_wall_normal_scheme)) {
            amrex::Abort("Error in CloudDropPC::loadParams() - invalid choice for wall_normal_interp ('" +
                         wall_normal_scheme_name + "'); expected linear, lagrange_quadratic_noslip, lagrange_quadratic_onesided, or solenoidal_consistent");
        }

        const bool has_explicit_tangential = pp.contains("wall_tangential_interp");
        std::string tangential_scheme_name =
            (m_wall_normal_scheme == DropNormalScheme::solenoidal_consistent) ? "solenoidal_noslip" : "ext_dir";
        pp.queryAdd("wall_tangential_interp", tangential_scheme_name);
        if (!DropAdvection::parseTangentialScheme(tangential_scheme_name, m_wall_tangential_scheme)) {
            amrex::Abort("Error in CloudDropPC::loadParams() - invalid choice for wall_tangential_interp ('" +
                         tangential_scheme_name + "'); expected ext_dir, foextrap, reflect_odd, or solenoidal_noslip");
        }

        std::string wall_interp_error;
        if (!DropAdvection::reconcileWallSchemes(
                m_wall_normal_scheme, m_wall_tangential_scheme, has_explicit_tangential, wall_interp_error))
        {
            amrex::Abort("Error in CloudDropPC::loadParams() - " + wall_interp_error);
        }

        if (m_wall_tangential_scheme == DropTangentialScheme::foextrap) {
            constexpr const char* boundary_face_labels[6] = {"xlo", "xhi", "ylo", "yhi", "zlo", "zhi"};
            constexpr int face_normal_dim[6]    = {0, 0, 1, 1, 2, 2};
            for (int f = 0; f < 6; ++f) {
                std::string face_input_prefix = std::string("sim.") + boundary_face_labels[f];
                ParmParse face_params(face_input_prefix);
                std::string face_kind_input;
                if (face_params.query("type", face_kind_input) <= 0) {
                    face_input_prefix = boundary_face_labels[f];
                    face_params = ParmParse(face_input_prefix);
                    face_params.query("type", face_kind_input);
                }
                if (amrex::toLower(face_kind_input) == "noslipwall") {
                    Vector<Real> wall_vel_vec(AMREX_SPACEDIM, Real(0.0));
                    if (face_params.queryarr("velocity", wall_vel_vec, 0, AMREX_SPACEDIM)) {
                        const int normal_dim = face_normal_dim[f];
                        const bool has_tangential_motion =
                            ((normal_dim != 0) && (wall_vel_vec[0] != Real(0.0))) ||
                            ((normal_dim != 1) && (wall_vel_vec[1] != Real(0.0))) ||
                            ((normal_dim != 2) && (wall_vel_vec[2] != Real(0.0)));
                        if (has_tangential_motion) {
                            amrex::Abort("Error in CloudDropPC::loadParams() - "
                                         "wall_tangential_interp = foextrap ignores the wall velocity "
                                         "and cannot be used with a moving NoSlipWall (" +
                                         face_input_prefix + ".velocity has nonzero tangential component); "
                                         "use reflect_odd, solenoidal_noslip, or ext_dir instead.");
                        }
                    }
                }
            }
        }

        std::string advect_scheme_name = "explicit_euler";
        pp.queryAdd("advection_integrator", advect_scheme_name);
        if (!DropAdvection::parseTimeStepper(advect_scheme_name, m_advection_scheme)) {
            amrex::Abort("Error in CloudDropPC::loadParams() - invalid choice for advection_integrator ('" +
                         advect_scheme_name + "'); expected explicit_euler (or euler) or rk2 (or midpoint)");
        }
    }
    pp.queryAdd("split_merge_amr", m_split_merge_on_regrid);
    pp.queryAdd("newton_solver_rtol", m_newton_relative_tolerance);
    pp.queryAdd("newton_solver_atol", m_newton_absolute_tolerance);
    pp.queryAdd("newton_solver_stol", m_newton_step_tolerance);
    pp.queryAdd("newton_solver_maxits", m_newton_max_iterations);
    pp.queryAdd("mass_change_unconverged_log", m_report_unconverged);
    pp.queryAdd("mass_change_unconverged_log_filename", m_mass_change_output_path);
    pp.queryAdd("distribution_grid_size", m_distribution_bin_count);
    pp.queryAdd("use_brownian_kernel", m_brownian_collision_enabled);
    pp.queryAdd("sigma0", m_smoothing_width_base);
    pp.queryAdd("jitter_in_cell", m_random_cell_placement);

    if (pp.contains("recycle_threshold")) {
        const std::string failure_reason = "Use \"inactive_threshold\" instead of \"recycle_threshold\"";
        amrex::Abort(failure_reason);
    }
    pp.queryAdd("inactive_threshold", m_deactivation_threshold);
    pp.queryAdd("write_inactive_plt", m_keep_inactive_drops);
    pp.queryAdd("recycle_xmin", m_replenish_xmin);
    pp.queryAdd("recycle_xmax", m_replenish_xmax);
    pp.queryAdd("recycle_ymin", m_replenish_ymin);
    pp.queryAdd("recycle_ymax", m_replenish_ymax);
    pp.queryAdd("recycle_zmin", m_replenish_zmin);
    pp.queryAdd("recycle_zmax", m_replenish_zmax);

    std::string integrator_name = "backward_euler";
    pp.queryAdd("mass_change_cfl", m_mass_change_courant_limit);
    pp.queryAdd("mass_change_ti_method", integrator_name);
    pp.queryAdd("mass_change_ventilation", m_ventilation_enabled);
    pp.queryAdd("ventilation_alpha1", m_ventilation_alpha1);
    pp.queryAdd("ventilation_beta1",  m_ventilation_beta1);
    pp.queryAdd("ventilation_alpha2", m_ventilation_alpha2);
    pp.queryAdd("ventilation_beta2",  m_ventilation_beta2);
    pp.queryAdd("ventilation_fcap",   m_ventilation_cap);
    if (integrator_name == "embeddedRk3") {
        m_mass_change_integrator = DropMassStepScheme::EMBEDDED3;
    } else if (integrator_name == "rk4") {
        m_mass_change_integrator = DropMassStepScheme::RK4;
    } else if (integrator_name == "backward_euler") {
        m_mass_change_integrator = DropMassStepScheme::BE;
    } else if (integrator_name == "crank_nicolson") {
        m_mass_change_integrator = DropMassStepScheme::CN;
    } else if (integrator_name == "dirk2") {
        m_mass_change_integrator = DropMassStepScheme::IMPLICIT2;
    } else {
        amrex::Abort("Error in CloudDropPC::loadParams() - invalid choice for mass change time integrator!");
    }

    pp.queryAdd("coalescence_kernel", coagulation_kernel_label);
    if (coagulation_kernel_label == "additive_sum_kernel") {
        m_collision_kernel = DropMergeKernelKind::additive_sum_kernel;
    } else if (coagulation_kernel_label == "gravity_collision_kernel") {
        m_collision_kernel = DropMergeKernelKind::gravity_collision_kernel;
    } else if (coagulation_kernel_label == "efficiency_collision_kernel") {
        m_collision_kernel = DropMergeKernelKind::efficiency_collision_kernel;
    } else if (coagulation_kernel_label == "table_collision_kernel") {
        m_collision_kernel = DropMergeKernelKind::table_collision_kernel;
    } else if (coagulation_kernel_label == "geometric") {
        m_collision_kernel = DropMergeKernelKind::geometric;
    } else {
        amrex::Abort("Error in CloudDropPC::loadParams() - invalid kernel choice!");
    }

    pp.queryAdd("kernel_relative_velocity", m_relative_velocity_mode);

    pp.queryAdd("ice_aggregation_efficiency", m_ice_aggregation_efficiency);

    {
        std::string input_key = "terminal_velocity_model";
        if (pp.contains(input_key.c_str())) {
            int model_count = pp.countval(input_key.c_str());
            AMREX_ALWAYS_ASSERT((model_count == 1) || (model_count == 2));
            pp.get(input_key.c_str(), m_terminal_velocity_water, 0);
            if (model_count > 1) { pp.get(input_key.c_str(), m_terminal_velocity_ice, 1); }
        }
    }

    m_coalescence_block_extent = IntVect(1);
    pp.queryarr("coalescence_bin_size", m_coalescence_block_extent);
    AMREX_ALWAYS_ASSERT(m_coalescence_block_extent.allGT(0));

    const auto cell_size_h = Geom(0).CellSize();
    const Real cell_volume = cell_size_h[0]*cell_size_h[1]*cell_size_h[2];

    pp.queryAdd("num_initializations", m_num_populations);
    m_initial_populations.resize(m_num_populations);
    m_num_cloud_drops_per_cell = 0;
    for (int i = 0; i < m_num_populations; i++) {
        m_initial_populations[i] = std::make_unique<DropInitialization>();
        m_initial_populations[i]->applyDefaults(Geom(0), m_species_material,m_aerosol_material);

        char index_label[12]; snprintf(index_label, sizeof(index_label), "%d", i);
        std::string prefix = m_name + "." + std::string(index_label);
        DropInputs in(m_name, prefix);
        m_initial_populations[i]->loadParams(in, Geom(0), m_species_material, m_aerosol_material);
        m_num_cloud_drops_per_cell += m_initial_populations[i]->dropsPerCell(cell_volume);
    }

    pp.queryAdd("num_injections", m_num_injection_sources);
    m_injection_sources.resize(m_num_injection_sources);
    for (int i = 0; i < m_num_injection_sources; i++) {
        m_injection_sources[i] = std::make_unique<DropInjection>();
        m_injection_sources[i]->applyDefaults(Geom(0), m_species_material,m_aerosol_material);

        char index_label[12]; snprintf(index_label, sizeof(index_label), "%d", i);
        std::string str = m_name + ".injection";
        std::string prefix = str + "." + std::string(index_label);
        DropInputs in(str, prefix);
        m_injection_sources[i]->loadParams(in, Geom(0), m_species_material, m_aerosol_material, a_step_size);
    }

    return;
}

void CloudDropPC::define (  const std::vector<Substance::Name>& a_species_props,
                               const std::vector<Substance::Name>& a_aerosol_material,
                               const BoxArray&                   a_ba,
                               const DistributionMapping&        a_dmap,
                               const double                      a_step_size )
{
    BL_PROFILE("CloudDropPC::define()");
    m_num_cloud_drops_per_cell = 0;
    m_num_nonconverged_drops = 0;

    m_species_material.clear();
    m_aerosol_material.clear();

    registerSpeciesMaterial( a_species_props );
    m_num_kinds = static_cast<int>(m_species_material.size());
    addAerosolMaterial( a_aerosol_material );
    m_num_aerosol_kinds = static_cast<int>(m_aerosol_material.size());

    AMREX_ALWAYS_ASSERT(m_num_kinds  > 0);
    AMREX_ALWAYS_ASSERT(m_num_kinds  <= DropInitLimits::max_species_count);
    AMREX_ALWAYS_ASSERT(m_num_aerosol_kinds <= DropInitLimits::max_aerosol_count);
    AMREX_ALWAYS_ASSERT(m_water_slot >= 0);

    register_droplet_fields();
    loadParams(a_step_size);

    setupDeviceProperties();

#ifdef AMREX_USE_GPU
    AMREX_ASSERT(!m_report_unconverged);
#endif
    if (m_report_unconverged) {
        m_mass_change_output_file.reset(fopen(m_mass_change_output_path.c_str(), "w"));
    }

    {
        unsigned long int seed;
        int use_fixed_seed = 0;
        long requested_seed = -1;
        ParmParse pp_atmsim("sim");
        pp_atmsim.queryAdd("seed_is_pinned", use_fixed_seed);
        pp_atmsim.queryAdd("random_seed", requested_seed);
        if (use_fixed_seed) {
            Print() << "Using fixed seed for CloudDropPC random engine.\n";
            seed = 1024UL;
        } else if (requested_seed >= 0) {
            seed = static_cast<unsigned long int>(requested_seed)
                 + static_cast<unsigned long int>(amrex::ParallelDescriptor::MyProc()) + 1UL;
        } else {
            std::random_device rd;
            std::uniform_int_distribution<unsigned long int> dist(0, std::numeric_limits<unsigned long int>::max());
            seed = dist(rd);
        }
        m_random_engine.seed(seed);
    }

    if (m_keep_inactive_drops) {
        m_inactive_output_field.define(a_ba, a_dmap, 1, 0);
        m_inactive_output_field.setVal(0.0);
    }
    amrex::ignore_unused(a_ba);
    amrex::ignore_unused(a_dmap);
}

void CloudDropPC::SeedParticles (const int a_lev, const double a_t, const UniqueFabPtr& a_ptr)
{
    amrex::ignore_unused(a_t);
    BL_PROFILE("CloudDropPC::SeedParticles()");

    if (a_lev == 0) {
        Print() << "CloudDropPC(" << m_name << "):\n"
                << "  Density scaling: " << (m_scale_with_density ? "true" : "false") << "\n"
                << "  Nucleate particles: " << (m_nucleation_enabled ? "true" : "false") << "\n"
                << "  Inactive particles threshold: " << m_deactivation_threshold << "\n"
                << "  Recycling bounding box: " <<    "[" << m_replenish_xmin << ", " << m_replenish_xmax << "] "
                                                  << " x [" << m_replenish_ymin << ", " << m_replenish_ymax << "] "
                                                  << " x [" << m_replenish_zmin << ", " << m_replenish_zmax << "]\n"
                << "  Advect with flow: " << (m_transport_by_flow ? "true" : "false") << "\n"
                << "  Advect with gravity: " << (m_transport_by_gravity ? "true" : "false") << "\n"
                << "  Advection integrator: "
                << DropAdvection::timeStepperName(m_advection_scheme) << "\n"
                << "  Wall-normal velocity interp: "
                << DropAdvection::normalSchemeName(m_wall_normal_scheme) << "\n"
                << "  Wall-tangential velocity interp: "
                << DropAdvection::tangentialSchemeName(m_wall_tangential_scheme) << "\n"
                << "  Prescribed advection: " << (m_use_imposed_velocity ? "true" : "false") << "\n"
                << "  Prescribed updraft [m/s]: " << m_imposed_vertical_velocity << "\n"
                << "  Random initial placement: " << (m_random_cell_placement ? "true" : "false") << "\n"
                << "  ApplyCollisions bin size: " << m_coalescence_block_extent << "\n"
                << "  Include Brownian coaslescence: "
                << (m_brownian_collision_enabled ? "true" : "false") << "\n";
        Print() << "  ApplyCollisions kernel: ";
        if (m_collision_kernel == DropMergeKernelKind::additive_sum_kernel) {
            Print() << "additive_sum_kernel" << "\n";
        } else if (m_collision_kernel == DropMergeKernelKind::gravity_collision_kernel) {
            Print() << "gravity_collision_kernel" << "\n";
        } else if (m_collision_kernel == DropMergeKernelKind::efficiency_collision_kernel) {
            Print() << "efficiency_collision_kernel" << "\n";
        } else if (m_collision_kernel == DropMergeKernelKind::table_collision_kernel) {
            Print() << "table_collision_kernel" << "\n";
        } else if (m_collision_kernel == DropMergeKernelKind::geometric) {
            Print() << "geometric" << "\n";
        }
        Print() << "  Kernel relative velocity: "
                << getEnumNameString(m_relative_velocity_mode) << "\n";
        Print() << "  Mass change time integrator: ";
        if (m_mass_change_integrator == DropMassStepScheme::EMBEDDED3) {
            Print() << "embeddedRk3";
        } else if (m_mass_change_integrator == DropMassStepScheme::RK4) {
            Print() << "rk4";
        } else if (m_mass_change_integrator == DropMassStepScheme::BE) {
            Print() << "backward_euler";
        } else if (m_mass_change_integrator == DropMassStepScheme::CN) {
            Print() << "crank_nicolson";
        } else if (m_mass_change_integrator == DropMassStepScheme::IMPLICIT2) {
            Print() << "dirk2";
        }
        Print() << " (cfl = " << m_mass_change_courant_limit << ")\n";
        Print() << "    Ventilation factor: "
                << (m_ventilation_enabled ? "true" : "false") << "\n";
        Print() << "    Terminal velocity model(s): "
                << getEnumNameString(m_terminal_velocity_water) << " (water)";
        if (m_ice_slot >= 0) {
            Print() << ", " << getEnumNameString(m_terminal_velocity_ice) << " (ice)";
        }
        Print() << "\n";
    }

    Print() << "CloudDropPC(" << m_name << ") SeedParticles at level " << a_lev << ":\n";

    for (int i = 0; i < m_num_populations; i++) {
        Print() << "  CloudDropPC(" << m_name << ") Initialization";
        if (m_num_populations > 1) { Print() << " " << i; }
        Print() << ":\n";
        if (a_lev == 0) {
            m_initial_populations[i]->reportSettings(m_species_material, m_aerosol_material);
        }
        addParticles( a_lev, a_ptr, *(m_initial_populations[i]), true );
        Print() << "  Particle container size (level " << a_lev << "): "
                << NumberOfParticlesAtLevel(a_lev) << "\n";
    }
    if (a_lev == 0) {
        Print() << "  Total number of lagrangiandroplets per cell: " << m_num_cloud_drops_per_cell << "\n";

        for (int i = 0; i < m_num_injection_sources; i++) {
            Print() << "  CloudDropPC(" << m_name << ") Injection";
            if (m_num_injection_sources > 1) { Print() << " " << i; }
            Print() << ":\n";
            m_injection_sources[i]->reportSettings(m_species_material, m_aerosol_material);
        }
    }
}

void CloudDropPC::SpawnParticles (const double a_t, const UniqueFabPtr& a_ptr, const double a_step_size)
{
    bool injected = false;
    for (int i = 0; i < m_num_injection_sources; i++) {
        const bool active = (m_injection_sources[i]->m_injection_rate > 0)
                         && (a_t >= m_injection_sources[i]->m_start_time)
                         && (a_t <= m_injection_sources[i]->m_stop_time);
        m_injection_sources[i]->advanceStep(a_step_size, active);
        if (active) {
            Print() << "CloudDropPC(" << m_name << "): "
                    << " injecting particles (" << i << ").\n";
            addParticles( 0, a_ptr, *(m_injection_sources[i]) );
            injected = true;
            Print() << "    Particle container size: " << NumDroplets() << "\n";
        }
    }
    if (injected) {
        Redistribute();
        AdjustParticlesAtLevelBoundary();
    }
}

void CloudDropPC::ScaleMultiplicityByDensity (const MultiFab& a_gas_density, int a_lev)
{
    BL_PROFILE("CloudDropPC::ScaleMultiplicityByDensity");
    if (!m_scale_with_density) { return; }

    const auto plo = Geom(a_lev).ProbLoArray();
    const auto dxi = Geom(a_lev).InvCellSizeArray();
    const auto domain = Geom(a_lev).Domain();

    visitParticleTiles(a_lev,
        [&](ParIterType&  , int grid, ParticleType* p_pbox,
            const DropletProcess::ParticleFieldPtrs& ptrs, int np)
    {
        auto density = a_gas_density[grid].const_array();

        ParallelFor(np, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }
            auto iv = getParticleCell(p, plo, dxi, domain);

            auto rho_air_cell = density(iv[0],iv[1],iv[2],0);
            ptrs.weight_ptr[i] = std::ceil(ptrs.weight_ptr[i]*rho_air_cell);
        });
    });
}

