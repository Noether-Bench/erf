AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    m_chamber_init_params.active,
    "CondenseVapor Chamber: initializer reached without a parsed configuration");
AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    sc.compressibility_mode[lev] == CompressionMode::BaseDensityWeighted,
    "CondenseVapor Chamber: every level must use sim.compressibility_mode = BaseDensityWeighted "
    "(BasePressureWeighted is not supported)");
AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    sc.terrain_mode == TerrainKind::None &&
    sc.buildings_repr_type == BuildingTreatment::None &&
    sc.grid_kind == MeshType::UniformSpacing,
    "CondenseVapor Chamber: terrain, building_mask, and non-Cartesian mesh modes are unsupported");
AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    atmsim_cloud_chamber::accepts_moisture_model(sc.moist_physics_kind),
    "CondenseVapor Chamber: unsupported humidity_in model in user_spec initializer");
AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
    m_chamber_init_params.vapor_on ==
        (sc.moist_physics_kind != MoistureScheme::None),
    "CondenseVapor Chamber: humidity_in-model selection and chamber configuration disagree");

const GpuArray<Real, AMREX_SPACEDIM> prob_lo = {
    geomdata.ProbLo(0), geomdata.ProbLo(1), geomdata.ProbLo(2)};
const GpuArray<Real, AMREX_SPACEDIM> dx = {
    geomdata.CellSize(0), geomdata.CellSize(1), geomdata.CellSize(2)};
const auto config = m_chamber_init_params;
const Real rdOverCp = sc.rdOverCp;
const SaturationFormula saturation_formula = sc.saturation_scheme;

ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
{
    const Real x = prob_lo[0] + (Real(i) + Real(0.5)) * dx[0];
    const Real y = prob_lo[1] + (Real(j) + Real(0.5)) * dx[1];
    const Real z = prob_lo[2] + (Real(k) + Real(0.5)) * dx[2];
    const Real rho = state(i,j,k,ConsDensity_comp);
    const Real temperature = atmsim_cloud_chamber::lerp_profile(
        config.start_temperature_bottom, config.start_temperature_top,
        z, config.prob_lo[2], config.prob_hi[2] - config.prob_lo[2]) +
        atmsim_cloud_chamber::sine_perturbation(
            x, y, z, config.prob_lo,
            GpuArray<Real, AMREX_SPACEDIM>{
                config.prob_hi[0] - config.prob_lo[0],
                config.prob_hi[1] - config.prob_lo[1],
                config.prob_hi[2] - config.prob_lo[2]},
            config.temp_perturb_scale);
    const Real target_pot_temp = config.phys_init_enabled ?
        temperature * std::pow(p_0 / hydrostatic_pressure(i,j,k), rdOverCp) :
        atmsim_cloud_chamber::pot_temp_at(config, x, y, z);
    state_disturbance(i,j,k,RhoPotTemp_comp) =
        rho * target_pot_temp - state(i,j,k,RhoPotTemp_comp);

    if (config.vapor_on) {
        const Real target_vapor = config.phys_init_enabled ?
            atmsim_cloud_chamber::mix_ratio_from_rh(
                temperature, hydrostatic_pressure(i,j,k), config.start_rel_humidity, saturation_formula) :
            atmsim_cloud_chamber::vapor_mix_at(config, z);
        state_disturbance(i,j,k,RhoMoist1_comp) =
            rho * target_vapor - state(i,j,k,RhoMoist1_comp);
        state_disturbance(i,j,k,RhoMoist2_comp) = -state(i,j,k,RhoMoist2_comp);
    }
});
