

#include "ATMSIM.H"
#include "AtmSim_Constants.H"
#include "AMReX_buildInfo.H"
#include "AtmSim_LsmSourceGitHash.H"
#include "ATMSIM_SBMConstraintBundles.H"
#include "ATMSIM_SBMFixtureValidation.H"
#include "ATMSIM_SBMParticleExchange.H"
#include "ATMSIM_SBMRebin.H"
#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMSpectralDriver.H"
#include "ATMSIM_SBMAMRSeamLedger.H"
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
#include "ATMSIM_SBMAMRVerify.H"
#endif

#include <algorithm>
#include <string>
#include <vector>

namespace {

atmsim_sbm::SBMSchema build_spectral_layout (const SolverSettings& choice)
{
    atmsim_sbm::SizeBinGridSpec grid;
    grid.grid_coordinate = atmsim_sbm::SpectrumAxisKind::Mass;
    grid.coord_unit_text = "kg";
    grid.edges.assign(choice.sbm_bin_edges.begin(), choice.sbm_bin_edges.end());
    grid.bin_anchors.assign(choice.sbm_bin_pivots.begin(), choice.sbm_bin_pivots.end());

    atmsim_sbm::SpectralDistributionSpec spectral_group;
    spectral_group.distribution_id = 0;
    spectral_group.meaning_key = "liquid_mass";
    spectral_group.phase = atmsim_sbm::DistributionForm::Aqueous;
    spectral_group.grid = std::move(grid);
    spectral_group.moment_scheme = choice.sbm_moment_order == 1 ?
        atmsim_sbm::MomentDegree::SingleMoment : atmsim_sbm::MomentDegree::DoubleMoment;

    atmsim_sbm::SBMSchemaSpec spec;
    spec.pop_list.push_back(std::move(spectral_group));
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    atmsim_sbm::sbm_qual_checks::augment_layout_spec(spec, choice);
#endif
    spec.liquid_split = {0, choice.sbm_cloud_rain_cut};
    const auto validation = atmsim_sbm::SBMSchema::validate(spec);
    if (!validation.valid) {
        amrex::Error("Invalid SBM configuration: " + validation.message);
    }
    return atmsim_sbm::SBMSchema(std::move(spec));
}

atmsim_sbm::ParticleExchangeConfig collect_mixing_settings (const SolverSettings& choice)
{
    atmsim_sbm::ParticleExchangeConfig mixing;
    std::string reason;
    if (!atmsim_sbm::parse_mixing_settings(choice.collect_mixing_settings,
                                              choice.sbm_particle_mix_kh,
                                              choice.sbm_particle_mix_kv,
                                              mixing, reason)) {
        amrex::Abort(reason);
    }
    return mixing;
}

void check_fixture_values (const atmsim_sbm::SBMSchema& layout,
                                 const amrex::Vector<amrex::Real>& values,
                                 const std::string& name)
{
    std::vector<amrex::Real> candidate(static_cast<std::size_t>(layout.ncomp()),
                                       amrex::Real(0.0));
    if (!values.empty()) {
        if (values.size() != static_cast<amrex::Long>(layout.ncomp())) {
            amrex::Error(name + " has " + std::to_string(values.size()) +
                " entries but the SBM layout has " + std::to_string(layout.ncomp()) +
                " components");
        }
        std::copy(values.begin(), values.end(), candidate.begin());
    }
    const auto conformance_report =
        atmsim_sbm::check_state_conformance(layout, candidate);
    if (!conformance_report.canonical) {
        const char* representation =
            conformance_report.moment_scheme == atmsim_sbm::MomentDegree::SingleMoment ?
            "one-moment" : "two-moment";
        amrex::Error("SBM fixture initial state is not canonical for selected spectral "
                     "representation: spectral_group=" +
            std::to_string(conformance_report.distribution_id) + " representation=" +
            representation + " bin=" + std::to_string(conformance_report.bin));
    }
    for (const auto& group : atmsim_sbm::make_constraint_bundles(layout)) {
        amrex::Real margin = amrex::Real(0.0);
        std::string violated_constraint;
        if (!group.is_feasible(candidate, &margin, &violated_constraint)) {
            std::string members;
            for (const int component : group.members) {
                members += (members.empty() ? "" : ",") + std::to_string(component) + "=" +
                           std::to_string(candidate[static_cast<std::size_t>(component)]);
            }
            amrex::Error("SBM fixture initial state is unrealizable: spectral_group=" +
                std::to_string(group.distribution_id) + " bin=" + std::to_string(group.bin) +
                " semantic=" + group.meaning_key + " violated_constraint=" + violated_constraint +
                " margin=" + std::to_string(margin) + " members={" + members + "}");
        }
    }
}

void check_amr_support (const SolverSettings& choice,
                                  const int max_level,
                                  const amrex::Vector<amrex::IntVect>& ref_ratio)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_level <= 1,
        "SBM supports at most two AMR levels (amr.max_level <= 1)");
    if (max_level == 0) return;
#ifdef AMREX_USE_FLOAT
    amrex::Abort("SBM AMR is qualified in double precision only; use amr.max_level = 0 "
                 "in a single-precision build");
#endif
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !ref_ratio.empty() && ref_ratio[0] == amrex::IntVect(2),
        "SBM AMR supports amr.ref_ratio = 2 in every direction only");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.coupling_mode == FeedbackMode::Feedback,
        "SBM AMR requires sim.coupling_mode = Feedback");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        choice.grid_kind == MeshType::UniformSpacing &&
        choice.terrain_mode == TerrainKind::None,
        "SBM AMR requires a UniformSpacing mesh without terrain");
    const auto uniform_across_levels = [] (const auto& level_values) {
        return std::all_of(level_values.begin(), level_values.end(),
                           [&] (const auto& value) { return value == level_values.front(); });
    };
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        uniform_across_levels(choice.compressibility_mode) &&
        uniform_across_levels(choice.stepping_scheme),
        "SBM AMR requires the same compressibility and sim.stepping_scheme on every level");
    const bool base_density_is_const =
        choice.startup_mode == InitialSource::Uniform ||
        choice.startup_mode == InitialSource::HomogeneousDensity ||
        choice.startup_mode == InitialSource::HomogeneousDensityLinearTheta;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        choice.compressibility_mode.front() == CompressionMode::DensityEvolving ||
        base_density_is_const,
        "SBM AMR with basedensityweighted levels requires a constant base density "
        "(sim.startup_mode = Uniform, HomogeneousDensity, or HomogeneousDensityLinearTheta)");
}

void check_mapped_advection (const SolverSettings& choice,
                                const int max_level,
                                const amrex::Vector<amrex::IntVect>& ref_ratio,
                                const bool boundary_plane_input_count)
{
    if (choice.moist_physics_kind != MoistureScheme::SBM) return;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(AMREX_SPACEDIM == 3,
        "SBM M3 mapped advection requires three dimensions");
    check_amr_support(choice, max_level, ref_ratio);
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    atmsim_sbm::sbm_qual_checks::check_run_config(choice, max_level);
#endif
    const bool basedensityweighted = !choice.compressibility_mode.empty() && choice.compressibility_mode[0] != CompressionMode::DensityEvolving;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::none_of(choice.compressibility_mode.begin(), choice.compressibility_mode.end(),
                     [] (CompressionMode type) {
                         return type == CompressionMode::BasePressureWeighted;
                     }),
        "SBM M3 does not yet support sim.compressibility_mode = BasePressureWeighted "
        "(the density evolves there; SBM has been validated with a fixed density only)");
    const bool grid_follows_terrain =
        choice.terrain_mode == TerrainKind::StaticConforming &&
        choice.grid_kind == MeshType::VaryingSpacing;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(basedensityweighted && grid_follows_terrain),
        "SBM M3 does not currently support basedensityweighted StaticConforming: the "
        "fitted-terrain basedensityweighted projection with spectral transport has not "
        "been qualified");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.terrain_mode == TerrainKind::None ||
                                     choice.terrain_mode == TerrainKind::StaticConforming,
        "SBM M3 requires static non-EB geometry; moving terrain and embedded boundaries are unsupported");
    const bool mesh_is_supported = choice.grid_kind == MeshType::UniformSpacing ||
        choice.grid_kind == MeshType::GradedSpacing ||
        (choice.grid_kind == MeshType::VaryingSpacing &&
         choice.terrain_mode == TerrainKind::StaticConforming);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mesh_is_supported,
        "SBM M3 supports UniformSpacing, GradedSpacing, or static fitted-mesh geometry");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.buildings_repr_type == BuildingTreatment::None,
        "SBM M3 requires buildings_repr_type=None");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        choice.stepping_scheme.size() == max_level + 1 &&
        std::none_of(choice.stepping_scheme.begin(), choice.stepping_scheme.end(),
                     [] (IntegratorKind type) {
                         return type == IntegratorKind::Split_Implicit;
                     }),
        "SBM M3 does not support acoustic substepping (sim.stepping_scheme = Split_Implicit)");
    for (int lev = 0; lev < static_cast<int>(choice.stepping_scheme.size()); ++lev) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            choice.compressibility_mode[lev] == CompressionMode::DensityEvolving ||
            choice.compressibility_mode[lev] == CompressionMode::BaseDensityWeighted,
            "SBM supports DensityEvolving and BaseDensityWeighted levels only (sim.compressibility_mode)");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            choice.compressibility_mode[lev] == CompressionMode::DensityEvolving ||
            choice.stepping_scheme[lev] == IntegratorKind::RK2 ||
            choice.stepping_scheme[lev] == IntegratorKind::MidPoint,
            "SBM M3 supports the basedensityweighted RK2 (Heun) and MidPoint integrators only");
    }
    {
        const auto mixing = collect_mixing_settings(choice);
        std::string reason;
        if (!atmsim_sbm::check_mixing_on_host(mixing, choice.turbSettings,
                                                    choice.diffusionSettings.transport_coeff_mode,
                                                    choice.grid_kind,
                                                    choice.sbm_particle_mix_terrain_check,
                                                    reason)) {
            amrex::Abort(reason);
        }
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.use_numeric_mixing,
        "SBM M3 does not support numerical diffusion");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.absorbSettings.sponge_mode == AbsorberKind::None,
        "SBM M3 does not support absorb_zone source terms");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.perturbation_active_anywhere(),
        "SBM M3 does not support velocity perturbations");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.user_w_subsidence,
        "SBM M3 does not support user_spec subsidence forcing");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.synoptic_forcing &&
                                     !choice.relax_from_input_sounding &&
                                     !choice.user_moisture_forcing &&
                                     !choice.use_file_driven_bcs,
        "SBM M3 does not support large-scale, nudging, user_spec humidity_in forcing, or real physical boundary conditions");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!boundary_plane_input_count,
        "SBM does not support sim.boundary_plane_input_count: an SBM inflow face takes its "
        "density from <face>.density and its spectrum from <face>.sbm_inflow_z");

    std::string case_title = "Unassigned";
    amrex::ParmParse pp_atmsim("sim");
    pp_atmsim.queryAdd("case_tag", case_title);
    const std::string scenario_name_folded = amrex::toLower(case_title);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        scenario_name_folded == "undefined" || scenario_name_folded == "sbm m3 periodic advection" ||
        scenario_name_folded == "scalar advection/diffusion",
        "SBM M3 supports only the qualified Unassigned, SBM M3 periodic advection, "
        "or Scalar Advection/Diffusion problem setups");
}

void check_inert_tracer_setup (const SolverSettings& choice,
                                              const int max_level,
                                              const amrex::Geometry& geom0)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.moist_physics_kind == MoistureScheme::None,
        "M2 auxiliary inert tracer fixture requires humidity_treatment=None");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(AMREX_SPACEDIM == 3,
        "M2 auxiliary inert tracer fixture requires three dimensions");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_level == 0,
        "M2 auxiliary inert tracer fixture supports one AMR level only");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.grid_kind == MeshType::UniformSpacing &&
                                     choice.terrain_mode == TerrainKind::None &&
                                     choice.buildings_repr_type == BuildingTreatment::None,
        "M2 auxiliary inert tracer fixture requires static Cartesian UniformSpacing geometry");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(geom0.isAllPeriodic(),
        "M2 auxiliary inert tracer fixture requires a fully periodic domain (geometry.is_periodic = 1 1 1)");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.apply_gravity,
        "M2 auxiliary inert tracer fixture requires gravity disabled");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.stepping_scheme.size() == 1 &&
                                     choice.stepping_scheme[0] != IntegratorKind::Split_Implicit,
        "M2 auxiliary inert tracer fixture does not support acoustic substepping");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(choice.diffusionSettings.transport_coeff_mode == TransportCoeffMode::None,
        "M2 auxiliary inert tracer fixture does not support scalar diffusion");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.use_numeric_mixing,
        "M2 auxiliary inert tracer fixture does not support numerical diffusion");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.turbSettings[0].use_eddy_diffusivity &&
                                     choice.turbSettings[0].large_eddy_model == SubgridType::None &&
                                     choice.turbSettings[0].rans_model == ClosureType::None &&
                                     choice.turbSettings[0].pbl_scheme == LayerScheme::None,
        "M2 auxiliary inert tracer fixture does not support LES, PBL, or turbulent diffusion");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!choice.advectionSettings.use_efficient_transport,
        "M2 auxiliary inert tracer fixture requires native scalar advection");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        choice.advectionSettings.dry_scalar_horizontal_scheme == AdvectionMethod::Symmetric_2nd &&
        choice.advectionSettings.dry_scalar_vertical_scheme == AdvectionMethod::Symmetric_2nd,
        "M2 auxiliary inert tracer fixture requires Symmetric_2nd dry scalar advection");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (choice.compressibility_mode[0] == CompressionMode::DensityEvolving) || choice.stepping_scheme[0] == IntegratorKind::RK2,
        "M2 auxiliary inert tracer fixture does not support BaseDensityWeighted MidPoint");

    std::string case_title = "Unassigned";
    amrex::ParmParse pp_atmsim("sim");
    pp_atmsim.queryAdd("case_tag", case_title);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        amrex::toLower(case_title) == "scalar advection/diffusion",
        "M2 auxiliary inert tracer fixture requires sim.case_tag=Scalar Advection/Diffusion");
}

}

using namespace amrex;

ATMSIM::ATMSIM ()
{
    ATMSIM_common_init();
}


void
ATMSIM::ATMSIM_common_init ()
{
    int seed_is_pinned = 0;
    long random_seed = -1;
    {
        ParmParse pp("sim");
        pp.queryAdd("seed_is_pinned", seed_is_pinned);
        pp.queryAdd("random_seed", random_seed);
    }
    if (seed_is_pinned) {
        Print() << "Fixing the random seed" << std::endl;
        InitRandom(1024UL, ParallelDescriptor::NProcs(), 1024UL);
    } else if (random_seed >= 0) {
        Print() << "Using user random seed " << random_seed << std::endl;
        auto s = static_cast<unsigned long>(random_seed);
        InitRandom(s + static_cast<unsigned long>(ParallelDescriptor::MyProc()) + 1UL,
                   ParallelDescriptor::NProcs(), s * 1234567UL + 12345UL);
    }

    if (ParallelDescriptor::IOProcessor()) {
        const char* atmsim_hash = buildInfoGetGitHash(1);
        const char* framework_hash = buildInfoGetGitHash(2);
        const char* land_model_hash = LandModelGitHash();
        const char* build_commit_hash = buildInfoGetBuildGitHash();
        const char* build_repo_label = buildInfoGetBuildGitName();

        if (strlen(atmsim_hash) > 0) {
          Print() << "\n"
                         << "ATMSIM git hash: " << atmsim_hash << "\n";
        }
        if (strlen(framework_hash) > 0) {
          Print() << "AMReX git hash: " << framework_hash << "\n";
        }
        if (strlen(land_model_hash) > 0) {
          Print() << "LSM-MP git hash: " << land_model_hash << "\n";
        }
        if (strlen(build_commit_hash) > 0) {
          Print() << build_repo_label << " git hash: " << build_commit_hash << "\n";
        }

        Print() << "\n";
    }

    int nlevs_max = max_level + 1;

    WindTurbineField.resize(nlevs_max);
    windfarm_vars.resize(nlevs_max);
    CellMarkers.resize(nlevs_max);

    heat_rate_mf.resize(nlevs_max);
    rad_flux_mf.resize(nlevs_max);
    twostream_solver.resize(nlevs_max);
    land_relaxation_model.resize(nlevs_max, solveConfig.radiationSettings);
    twostream_solver.bind_land_source(&land_relaxation_model);
    land_relaxation_model.set_surface_type_provider([this] (int l) { return ebal_type_maps(l); });
    rrtmgp_lsm_obj.resize(nlevs_max, land_relaxation_model, solveConfig.radiationSettings);

    lsm.Set_Levels(nlevs_max);
    land_store.resize(nlevs_max);
    land_flux.resize(nlevs_max);

    urban_store.resize(nlevs_max);
    urban_flux_store.resize(nlevs_max);

    nudging_ref_fields.resize(nlevs_max);
    lsforce_data.resize(nlevs_max);

    rhotheta_forcing.resize(nlevs_max);
    rhoqt_forcing.resize(nlevs_max);
    host_subsidence_w.resize(nlevs_max);
    d_subsidence_w.resize(nlevs_max);

    m_canopy_drag.resize(nlevs_max);
    for (int lev = 0; lev <= max_level; ++lev) { m_canopy_drag[lev] = nullptr;}

    m_SurfaceLayer.resize(AMREX_SPACEDIM*2);

    ReadParameters();
    check_mapped_advection(solveConfig, max_level, refRatio(), boundary_plane_input_count != 0);
    bool inert_tracer_probe_on = false;
    ParmParse aux_parser("sim");
    aux_parser.queryAdd("inert_tracer_probe_on", inert_tracer_probe_on);
    if (inert_tracer_probe_on) {
        check_inert_tracer_setup(solveConfig, max_level, geom[0]);
        passive_tracer_model = std::make_unique<atmsim_ancillary::AncillaryInertTracer>(max_level + 1);
    }
    if (solveConfig.moist_physics_kind == MoistureScheme::SBM) {
        auto layout = build_spectral_layout(solveConfig);
        check_fixture_values(layout, solveConfig.sbm_seed_state,
                                   "sbm_seed_state");
        if (!solveConfig.sbm_seed_state_upper.empty()) {
            check_fixture_values(layout, solveConfig.sbm_seed_state_upper,
                                       "sbm_seed_state_upper");
        }
        sbm_state_mgr = std::make_unique<atmsim_sbm::SBMLevelStore>(
            std::move(layout), max_level + 1);
        sbm_transport_obj = std::make_unique<atmsim_sbm::SBMSpectralDriver>(
            sbm_state_mgr->layout(), max_level + 1,
            atmsim_sbm::SBMSpectralDriver::default_bundle_limit_per_chunk, false);
        {
            const auto mixing = collect_mixing_settings(solveConfig);
            atmsim_ancillary::DiffusionGrid diffusion_grid_kind = atmsim_ancillary::DiffusionGrid::UniformSpacing;
            std::string reason;
            const bool terrain_check_enabled =
                solveConfig.sbm_particle_mix_terrain_check;
            if (mixing.policy != atmsim_sbm::ParticleExchangePolicy::None &&
                !atmsim_sbm::check_mixing_grid(solveConfig.grid_kind, diffusion_grid_kind, reason,
                                               terrain_check_enabled)) {
                amrex::Abort(reason);
            }
            sbm_transport_obj->configure_particle_mixing(mixing, diffusion_grid_kind,
                                               {terrain_check_enabled, true});
            if (mixing.policy != atmsim_sbm::ParticleExchangePolicy::None &&
                diffusion_grid_kind == atmsim_ancillary::DiffusionGrid::VaryingSpacing) {
                amrex::Print() << "WARNING: SBM particle mixing on a terrain-fitted mesh is "
                                  "enabled for sbm_qual_checks only "
                                  "(sim.sbm_particle_mix_terrain_check)\n";
            }
            if (mixing.policy != atmsim_sbm::ParticleExchangePolicy::None) {
                amrex::Print() << "SBM particle mixing: " << mixing.identity() << "\n";
            }
        }
        sbm_transport_obj->enable_zero_flow_checks(
            solveConfig.sbm_amr_check_expect_zero_flow);
    }
    run_lineage = atmsim_provenance::get_run_provenance();
    setupMicrophysics(nlevs_max);
    setupFireModel(nlevs_max);
    setupFloodModel(nlevs_max);

    if (solveConfig.turbine_array_type != WindParkKind::None) {
        setupWindFarmModels(nlevs_max);
    }

    {
        amrex::ParmParse structure_parser("sim.structures");
        if (structure_parser.contains("model")) {
            amrex::Abort("sim.structures.model needs ATMSIM built with the structure coupling"
                         " (ATMSIM_ENABLE_MOVING_BODIES=ON in CMake, USE_MOVING_BODIES=TRUE in GNU make)");
        }
    }

    shoc_level_drivers.resize(nlevs_max);
    for (int lev = 0; lev <= max_level; ++lev) {
        if (solveConfig.turbSettings[lev].uses_native_closure()) {
            shoc_level_drivers[lev] = std::make_unique<ClosureDriver>(lev, solveConfig);
        }
    }

    edmf_level_states.resize(nlevs_max);
    for (int lev = 0; lev <= max_level; ++lev) {
        if (solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF_EDMF) {
            edmf_level_states[lev] = std::make_unique<twohalf_edmf::PblStateStore>(lev, SolverSettings::saturation_scheme);
            if (edmf_level_states[lev]->options().top_down_mix_mode > 0 && solveConfig.radiation_type == RadiationKind::None) {
                Abort("sim.twohalf_edmf.top_down_mix_mode = 1 needs a radiativetransfer model (sim.radiation_model)");
            }
        }
    }

    rad.resize(nlevs_max);
    for (int lev = 0; lev <= max_level; ++lev) {
        if (solveConfig.radiation_type == RadiationKind::CORRELATED_K) {
        } else if (solveConfig.radiation_type == RadiationKind::Simple) {
            rad[lev] = std::make_unique<BulkFluxRadiation>(lev, solveConfig);
            rad[lev]->setDiagnosticPeriod(rad_datalog_int);
        } else if (solveConfig.radiation_type == RadiationKind::BiStream) {
        } else if (solveConfig.radiation_type != RadiationKind::None) {
            Abort("Don't know this radiativetransfer model!");
        }
    }
    const std::string& plot3d_key_1 = "plot_vars_1"  ; setPlotVariables(plot3d_key_1,snap3d_var_names_1);
    const std::string& plot3d_key_2 = "plot_vars_2"  ; setPlotVariables(plot3d_key_2,snap3d_var_names_2);
    setSubboxVariables("subvol_sampling_vars",subbox3d_var_list);

    stretch_dz_host.resize(nlevs_max);
    stretch_dz_dev.resize(nlevs_max);

    level_heights_stag.resize(max_level+1);
    build_z_levels(level_heights_stag,
                 stretch_dz_host,
                 stretch_dz_dev,
                 geom,
                 refRatio(),
                 solveConfig.grid_expansion_ratio,
                 solveConfig.dz0);

    if (SolverSettings::grid_kind == MeshType::GradedSpacing ||
        SolverSettings::grid_kind == MeshType::VaryingSpacing) {
        int nz = geom[0].Domain().length(2) + 1;
        if (std::fabs(level_heights_stag[0][nz-1]-geom[0].ProbHi(2)) > Real(1.0e-4)) {
            Print() << "WARNING: geometry.prob_hi[2] = " << geom[0].ProbHi(2)
                << " does not match the highest z level, " << level_heights_stag[0][nz-1]
                << "; the domain top is z = " << level_heights_stag[0][nz-1] << std::endl;
        }
        if (std::fabs(level_heights_stag[0][0]-geom[0].ProbLo(2)) > Real(1.0e-4)) {
            Print() << "WARNING: geometry.prob_lo[2] = " << geom[0].ProbLo(2)
                << " does not match the lowest z level, " << level_heights_stag[0][0]
                << "; the domain bottom is z = " << level_heights_stag[0][0] << std::endl;
        }
    }

    if ((solveConfig.fixed_massflux_u != 0) || (solveConfig.fixed_massflux_v != 0)) {
        if (solveConfig.grid_kind == MeshType::UniformSpacing) {
            const bool lo_height_unset = (solveConfig.fixed_massflux_layer_bottom == amrex::Real(-sentinel_large_value));
            const bool hi_height_unset = (solveConfig.fixed_massflux_layer_top == amrex::Real( sentinel_large_value));
            const Real massflux_lo_height = solveConfig.fixed_massflux_layer_bottom - geom[0].ProbLo(2);
            const Real massflux_hi_height = solveConfig.fixed_massflux_layer_top - geom[0].ProbLo(2);
            const Real dz = geom[0].CellSize(2);
            if (lo_height_unset) {
                solveConfig.fixed_massflux_k_bottom = geom[0].Domain().smallEnd(2);
            } else {
                solveConfig.fixed_massflux_k_bottom = static_cast<int>(std::ceil(massflux_lo_height / dz - half_value));
            }
            if (hi_height_unset) {
                solveConfig.fixed_massflux_k_top = geom[0].Domain().bigEnd(2);
            } else {
                solveConfig.fixed_massflux_k_top = static_cast<int>(std::floor(massflux_hi_height / dz - half_value));
            }
        } else if (solveConfig.grid_kind == MeshType::GradedSpacing) {
            const Real massflux_lo_height = solveConfig.fixed_massflux_layer_bottom;
            const Real massflux_hi_height = solveConfig.fixed_massflux_layer_top;
            solveConfig.fixed_massflux_k_bottom = geom[0].Domain().smallEnd(2);
            solveConfig.fixed_massflux_k_top = geom[0].Domain().bigEnd(2) + 1;
            for (int k=0; k <= geom[0].Domain().bigEnd(2)+1; ++k) {
                if (level_heights_stag[0][k] <= massflux_lo_height) solveConfig.fixed_massflux_k_bottom = k;
                if (level_heights_stag[0][k] <= massflux_hi_height) solveConfig.fixed_massflux_k_top = k;
            }
        } else {
            Error("Const massflux with variable dz not supported -- planar averages are on k rather than constant-z planes");
        }

        Print() << "Constant mass flux based on k in ["
            << solveConfig.fixed_massflux_k_bottom << ", " << solveConfig.fixed_massflux_k_top << "]" << std::endl;
    }

#ifdef ATMSIM_REMORA_FORCE_PROBINIT_LINK
    extern void atmsim_probinit_link_anchor_func () noexcept;
    atmsim_probinit_link_anchor_func();
#endif
    {
        RealArray problo{AMREX_D_DECL(geom[0].ProbLo(0), geom[0].ProbLo(1), geom[0].ProbLo(2))};
        RealArray probhi{AMREX_D_DECL(geom[0].ProbHi(0), geom[0].ProbHi(1), geom[0].ProbHi(2))};
        if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
            problo[2] = level_heights_stag[0].front();
            probhi[2] = level_heights_stag[0].back();
        }
        prob = amrex_probinit(problo.data(), probhi.data());
    }
    prob->set_physical_z_levels(level_heights_stag);

    ParmParse pp_atmsim("sim");
    std::string case_tag;
    pp_atmsim.queryAdd("case_tag", case_tag);
    const std::string scenario_name_lower = amrex::toLower(case_tag);
    if (scenario_name_lower == "condensevapor chamber" || scenario_name_lower == "cloudchamber") {
        chamber_setup = atmsim_cloud_chamber::build_chamber_config(
            geom[0], solveConfig.moist_physics_kind, solveConfig.diffusionSettings);
    }
    {
        int budget_period = 0;
        pp_atmsim.queryAdd("cloud_chamber_budget_interval", budget_period);
        if (budget_period > 0) {
            if (!chamber_setup.active ||
                !chamber_setup.phys_init_enabled ||
                (solveConfig.moist_physics_kind != MoistureScheme::None &&
                 solveConfig.moist_physics_kind != MoistureScheme::SaturationAdjust)) {
                Error("CondenseVapor Chamber: cloud_chamber_budget_interval supports only physical_temperature_rh with dry mode or SaturationAdjust; bulk and other active humidity_in models are unsupported");
            }
            chamber_budget_tracker = std::make_unique<ScalarBudgetLedger>(budget_period);
        }
    }



    t_new.resize(nlevs_max, zero);
    t_old.resize(nlevs_max, -sentinel_large_value);
    dt.resize(nlevs_max, std::min(static_cast<double>(sentinel_large_value),initial_max_timestep));
    mri_substep_ratio.resize(nlevs_max, 1);

    vars_next.resize(nlevs_max);
    vars_prev.resize(nlevs_max);
    pressure_grad.resize(nlevs_max);

    pp_incr.resize(nlevs_max);
    exner_upw_dir.resize(nlevs_max);
    exner_upw_dir_stage.resize(nlevs_max);
    exner_adv_rt.resize(nlevs_max);
    exner_src.resize(nlevs_max);

    lagged_rt_increment.resize(nlevs_max);
    microphys_heating.resize(nlevs_max);
    mean_xmom.resize(nlevs_max);
    mean_ymom.resize(nlevs_max);
    mean_zmom.resize(nlevs_max);

    mom_x_new.resize(nlevs_max);
    mom_y_new.resize(nlevs_max);
    mom_z_new.resize(nlevs_max);

    mom_x_old.resize(nlevs_max);
    mom_y_old.resize(nlevs_max);
    mom_z_old.resize(nlevs_max);

    zmom_crse_mf.resize(nlevs_max);

    for (int lev = 0; lev < nlevs_max; ++lev) {
        vars_next[lev].resize(Vars::NumTypes);
        vars_prev[lev].resize(Vars::NumTypes);
        pressure_grad[lev].resize(AMREX_SPACEDIM);
    }

    multirate_integrators.resize(nlevs_max);

    bcfuncs_cons.resize(nlevs_max);
    bcfuncs_u.resize(nlevs_max);
    bcfuncs_v.resize(nlevs_max);
    bcfuncs_w.resize(nlevs_max);
    bcfuncs_base.resize(nlevs_max);
    bcfuncs_base_new.resize(nlevs_max);

    xvel_bc_buf.resize(nlevs_max);
    yvel_bc_buf.resize(nlevs_max);
    zvel_bc_buf.resize(nlevs_max);
    th_bc_list.resize(nlevs_max);

    advective_flux_register.resize(nlevs_max);
    sbm_level_fluxregs.resize(nlevs_max);

    Tau.resize(nlevs_max);
    Stress_adjust.resize(nlevs_max);
    subfilter_hfx1_lev.resize(nlevs_max);  subfilter_hfx2_lev.resize(nlevs_max);  subfilter_hfx3_lev.resize(nlevs_max);
    subfilter_diss_lev.resize(nlevs_max);
    subfilter_q1fx1_lev.resize(nlevs_max); subfilter_q1fx2_lev.resize(nlevs_max); subfilter_q1fx3_lev.resize(nlevs_max);
    subfilter_q2fx3_lev.resize(nlevs_max);
    turbDiffusivity_lev.resize(nlevs_max);
    strain_sq_lev.resize(nlevs_max);
    embedded_stress.resize(nlevs_max);
    heat_flux_zface_eb.resize(nlevs_max);

    sst_by_lev.resize(nlevs_max);
    tsk_by_lev.resize(nlevs_max);
    land_flag_lev.resize(nlevs_max);
    base_lmask_lev.resize(nlevs_max);

    vegetation_class_lev.resize(nlevs_max);
    soil_class_lev.resize(nlevs_max);
    urban_share_lev.resize(nlevs_max);

    z_phys_nd.resize(nlevs_max);
    z_phys_center.resize(nlevs_max);
    z_surface_node.resize(nlevs_max);
    jacobian_cc.resize(nlevs_max);
    ax.resize(nlevs_max);
    ay.resize(nlevs_max);
    az.resize(nlevs_max);

    z_node_new_mf.resize(nlevs_max);
    jacobian_cc_new.resize(nlevs_max);

    z_node_src_mf.resize(nlevs_max);
    z_cc_src_mf.resize(nlevs_max);
    jacobian_cc_src.resize(nlevs_max);
    xarea_src.resize(nlevs_max);
    yarea_src.resize(nlevs_max);
    zarea_src.resize(nlevs_max);

    z_t_rk_mf.resize(nlevs_max);

    blank_mf_list.resize(nlevs_max);
    blank_xface_list.resize(nlevs_max);
    blank_yface_list.resize(nlevs_max);
    blank_zface_list.resize(nlevs_max);
    immersed_wall_xzface.resize(nlevs_max);
    immersed_wall_yzface.resize(nlevs_max);
    immersed_wall_zface.resize(nlevs_max);
    immersed_wall_heat_flux.resize(nlevs_max);
    immersed_wall_moisture_flux.resize(nlevs_max);
    immersed_wall_tke_target.resize(nlevs_max);
    immersed_wall_height.resize(nlevs_max);

    wall_dist_mf.resize(nlevs_max);

    ba_line.resize(nlevs_max);
    ba2d.resize(nlevs_max);
    column_k_range.resize(nlevs_max);
    iface_implicit_masks.resize(nlevs_max);

    mf_surface_pressure.resize(nlevs_max);

    mapfac.resize(nlevs_max);

    fine_mask.resize(nlevs_max);

    xflux_mask_mf.resize(nlevs_max);
    yflux_mask_mf.resize(nlevs_max);
    zflux_mask_mf.resize(nlevs_max);
    shell_xforce_mf.resize(nlevs_max);
    shell_yforce_mf.resize(nlevs_max);
    shell_zforce_mf.resize(nlevs_max);

    background_state.resize(nlevs_max);
    reference_state_new.resize(nlevs_max);

    sig_wave_height.resize(nlevs_max);
    WaveLength.resize(nlevs_max);

    pot_temp_prim.resize(nlevs_max);

    vapor_mix_prim.resize(nlevs_max);

    rain_mix_prim.resize(nlevs_max);

    vel_time_mean.resize(nlevs_max);
    t_avg_count.resize(nlevs_max);

    interval_averages.resize(nlevs_max);
    t_mean_count.resize(nlevs_max);
    interval_reset_applied = 0;

    north_mf.resize(nlevs_max);
    lon_fields.resize(nlevs_max);
    meso_surface_fields.resize(nlevs_max);
    for (int lev = 0; lev < max_level; ++lev) {
        north_mf[lev] = nullptr;
        lon_fields[lev] = nullptr;
    }

    sinLatMap_m.resize(nlevs_max);
    latCosine_m.resize(nlevs_max);
    for (int lev = 0; lev < max_level; ++lev) {
        sinLatMap_m[lev] = nullptr;
        latCosine_m[lev] = nullptr;
    }

    host_damping_ptrs.resize(nlevs_max);
    d_rayleigh_profiles.resize(nlevs_max);
    host_taper_ptrs.resize(nlevs_max);
    d_sinesq_profiles.resize(nlevs_max);
    host_taper_stag_ptrs.resize(nlevs_max);
    d_sinesq_staggered_profiles.resize(nlevs_max);

    density_plane_avg.resize(nlevs_max);
    temp_horiz_mean.resize(nlevs_max);

    setup_refine_criteria();

    for (int lev = 0; lev < max_level; ++lev)
    {
       Print() << "Refinement ratio at level " << lev+1 << " set to be " <<
          ref_ratio[lev][0]  << " " << ref_ratio[lev][1]  <<  " " << ref_ratio[lev][2] << std::endl;
    }

    eb.resize(max_level+1);
    eb_index_space.resize(max_level+1, nullptr);
    building_roof_fields.resize(max_level+1);
    obstacle_top_heights.resize(max_level+1);
    for (int lev = 0; lev < max_level + 1; lev++){
        eb[lev] = std::make_unique<eb_>();
    }

    initializeEB();

    forecast_buffer_1.resize(nlevs_max);
    forecast_buffer_2.resize(nlevs_max);
    forecast_buffer_interp.resize(nlevs_max);

    sfc_state_a.resize(nlevs_max);
    sfc_state_b.resize(nlevs_max);
    sfc_state_mid.resize(nlevs_max);

    mfs_surface_fluxes.resize(nlevs_max);
}

void
ATMSIM::setupMicrophysics (const int& a_max_levels  )
{
    if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::GridBased) {

        micro = std::make_unique<GridMicrophysics>(a_max_levels, solveConfig.moist_physics_kind);

    } else if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
        micro = std::make_unique<ParticleMicrophysics>(a_max_levels, solveConfig.moist_physics_kind);
        const auto& container_label( dynamic_cast<ParticleMicrophysics&>(*micro).getName() );
        particleStore.registerName( container_label );

    }

    solveConfig.diffusionSettings.n_wet_vars = micro->Get_Field_Moist_Size();
    AMREX_ALWAYS_ASSERT(solveConfig.diffusionSettings.n_wet_vars >= 0 &&
                        solveConfig.diffusionSettings.n_wet_vars <= NHUMID_max);
    solveConfig.diffusionSettings.nonmoist_species_count = micro->Get_Field_NonMoist_Size();
    const int nq = micro->Get_Total_Comp_Count();
    AMREX_ALWAYS_ASSERT(solveConfig.diffusionSettings.nonmoist_species_count >= 0 &&
                        RhoMoist1_comp + nq <= NCOMP_max);
    for (int q = 0; q < nq; ++q) {
        solveConfig.diffusionSettings.species_is_diagnostic[q] = micro->Field_Is_Diagnostic(q);
    }

    moist_mf_list.resize(a_max_levels);
    surface_precip_mf.resize(a_max_levels);
    return;
}

void
ATMSIM::setupFireModel (const int&    )
{
    {
        amrex::ParmParse pp("sim.fire"); bool want = false; pp.query("enable", want);
        if (want) { amrex::Abort("sim.fire.enable = true but this executable was built without the fire coupling"
                                 "; rebuild with it (CMake ATMSIM_ENABLE_FIRE=ON, GNU make USE_FIRE=TRUE)"
                                 " and a fire engine directory (GNU make FIRE_HOME, CMake ATMSIM_FIRE_ENGINE_DIRS)"); }
    }
}

void
ATMSIM::setupFloodModel (const int&    )
{
    {
        amrex::ParmParse pp("sim.flood"); bool want = false; pp.query("enable", want);
        if (want) { amrex::Abort("sim.flood.enable = true but this executable was built without the flood coupling"
                                 "; rebuild with it (CMake ATMSIM_ENABLE_FLOOD=ON, GNU make USE_FLOOD=TRUE)"
                                 " and a flood engine directory (GNU make FLOOD_HOME, CMake ATMSIM_FLOOD_ENGINE_DIRS)"); }
    }
}

void
ATMSIM::setupWindFarmModels (const int& a_max_levels  )
{
    wind_farm_obj = std::make_unique<TurbineArray>(a_max_levels, solveConfig.turbine_array_type);
}

ATMSIM::~ATMSIM () = default;
