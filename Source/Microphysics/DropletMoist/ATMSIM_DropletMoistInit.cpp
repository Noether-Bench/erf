#include <algorithm>

#include "ATMSIM_DropletMoist.H"
#include "ATMSIM_SubstanceMaterial.H"


using namespace amrex;

void DropletMoist::Define (SolverSettings& a_solver_config)
{
    BL_PROFILE("DropletMoist::Define()");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(a_solver_config.c_p) && a_solver_config.c_p > Real(0),
                                     "SDM requires finite positive c_p");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(a_solver_config.rdOverCp == R_d / a_solver_config.c_p &&
                                     std::isfinite(a_solver_config.rdOverCp) && a_solver_config.rdOverCp > Real(0),
                                     "SDM requires rdOverCp = R_d/c_p");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!a_solver_config.compressibility_mode.empty(),
                                     "SDM requires per-level compressibility configuration");
    m_heat_cap = a_solver_config.c_p;
    m_rdOverCp = a_solver_config.rdOverCp;
    m_compress_model = a_solver_config.compressibility_mode;
    m_nonuniform_dz = (a_solver_config.grid_kind != MeshType::UniformSpacing);
}

void DropletMoist::loadParams ()
{
    BL_PROFILE("DropletMoist::loadParams");
    ParmParse pp(m_name);

    m_flag_phase_shift = true;
    pp.queryAdd("include_phase_change", m_flag_phase_shift);
    m_flag_particle_motion = true;
    pp.queryAdd("include_advection", m_flag_particle_motion);
    m_flag_droplet_merge = true;
    pp.queryAdd("include_coalescence", m_flag_droplet_merge);

    m_with_cold_phase = true;
    pp.queryAdd("include_cold_processes", m_with_cold_phase);

    std::string startup_mode = "uniform";
    pp.query("distribution_type", startup_mode);
    if (startup_mode != "uniform") {
        amrex::Abort("super_droplets_moisture.distribution_type = " + startup_mode
                     + " is not available; only uniform is");
    }

    m_rain_radius = Real(4.0e-5);
    pp.queryAdd("radius_raindrop", m_rain_radius);

    m_rime_mass_ratio = 0.3;
    pp.queryAdd("rime_mass_ratio", m_rime_mass_ratio);

    m_no_feedback = false;
    pp.queryAdd("kinematic_mode", m_no_feedback);

    m_sim_dim = DropletSimulationDim::volume_3d;
    pp.queryAdd("dimensionality", m_sim_dim);

    m_reuse_particles = false;
    pp.queryAdd("recycle_particles", m_reuse_particles);


    m_kinds.clear();
    m_water_slot = static_cast<int>(m_kinds.size());
    m_kinds.push_back(Substance::Name::H2O);
    if (m_with_cold_phase) {
        m_ice_slot = m_kinds.size();
        m_kinds.push_back(Substance::Name::ice);
    }
    m_kind_start = m_kinds.size();
    std::string kind_key = "species";
    if (pp.contains(kind_key.c_str())) {
        int n_species = pp.countval(kind_key.c_str());
        Substance::Name kind_name;
        for (int i = 0; i < n_species; i++) {
            pp.get(kind_key.c_str(), kind_name, i);
            if (std::find(m_kinds.begin(), m_kinds.end(), kind_name) != m_kinds.end()) {
                amrex::Abort("DropletMoist: species "+amrex::getEnumNameString(kind_name)
                             +" is already subgrid_rate; remove it from super_droplets_moisture.species");
            }
            m_kinds.push_back(kind_name);
        }
    }
    m_num_kinds = static_cast<int>(m_kinds.size());
    m_num_nonmoist_kinds = m_num_kinds - m_kind_start;
    m_nonmoist_state_count = (m_num_nonmoist_kinds)*2;

    if (m_num_nonmoist_kinds > 5) {
        amrex::Abort("DropletMoist: cannot run with more than 5 non-moisture_flag species (see AtmSim_IndexMap.H, definitions of NBOUNDARY_max and NCOMP_max).");
    }

    m_aerosol_kinds.clear();
    std::string aerosol_key = "aerosols";
    if (pp.contains(aerosol_key.c_str())) {
        int num_aerosol_kinds = pp.countval(aerosol_key.c_str());
        Substance::Name aerosol_kind;
        for (int i = 0; i < num_aerosol_kinds; i++) {
            pp.get(aerosol_key.c_str(), aerosol_kind, i);
            m_aerosol_kinds.push_back(aerosol_kind);
        }
    }
    m_num_aerosol_kinds = static_cast<int>(m_aerosol_kinds.size());

    m_diagnostics_interval = 1;
    pp.queryAdd("diagnostics_interval", m_diagnostics_interval);

    m_num_substeps_phase_shift = 1;
    pp.queryAdd("num_substeps_phase_change", m_num_substeps_phase_shift);

    m_init_relaxation = false;
    pp.queryAdd("initial_phase_change_relaxation", m_init_relaxation);
    m_init_relaxation_time = Real(10.0);
    pp.queryAdd("initial_phase_change_relaxation_time", m_init_relaxation_time);

    return;
}

void DropletMoist::Init ( const MultiFab&   a_conserved,
                                const BoxArray&,
                                const Geometry&   a_geom,
                                const Real&       a_step_size,
                                UniqueFabPtr&,
                                UniqueFabPtr& )
{
    BL_PROFILE("DropletMoist::Init()");
    m_time_step = a_step_size;
    m_geom = a_geom;

    m_mic_slot_map = {   MicVar_Droplet::q_t,
                        MicVar_Droplet::q_v,
                        MicVar_Droplet::q_c,
                        MicVar_Droplet::cloud_rate,
                        MicVar_Droplet::q_r,
                        MicVar_Droplet::q_i,
                        MicVar_Droplet::q_g,
                        MicVar_Droplet::water_sat,
                        MicVar_Droplet::rain_precip_sum,
                        MicVar_Droplet::graupel_precip_sum,
                        MicVar_Droplet::snow_precip_sum,
                        MicVar_Droplet::total_precip_sum };
    AMREX_ALWAYS_ASSERT(m_moist_field_count == m_mic_slot_map.size());

    const int num_micro_fabs =   MicVar_Droplet::VarCount
                             + m_num_nonmoist_kinds * MicVar_Droplet_Species::VarCount
                             + m_num_aerosol_kinds * MicVar_Droplet_Aerosols::VarCount;
    m_mic_fabs.resize(1);
    m_mic_fabs[0].resize(num_micro_fabs);
    for (auto i(0); i < num_micro_fabs; i++) {
      m_mic_fabs[0][i] = std::make_shared<MultiFab> ( a_conserved.boxArray(),
                                                          a_conserved.DistributionMap(),
                                                          1,
                                                          a_conserved.nGrowVect() );
      m_mic_fabs[0][i]->setVal(0.0);
    }

    m_droplet_container = new CloudDropPC ( a_geom,
                                            a_conserved.DistributionMap(),
                                            a_conserved.boxArray(),
                                            m_kinds,
                                            m_aerosol_kinds,
                                            m_time_step,
                                            m_name );
    m_droplet_container->setStretchedSpacing(m_nonuniform_dz);
    loadDsdProbeConfig();

    amrex::Print() << "DropletMoist:\n"
                   << "    diagnostics_interval: " << m_diagnostics_interval << "\n"
                   << "    include low_t_flag processes: " << (m_with_cold_phase ? "true" : "false") << "\n"
                   << "    condensevapor/rainfall_src radius: " << m_rain_radius << " [m]\n"
                   << "    kinematic mode: " << (m_no_feedback?"true":"false") << "\n"
                   << "    dimensionality: " << amrex::getEnumNameString(m_sim_dim)  << "\n"
                   << "    include phase change: "
                   << (m_flag_phase_shift ? "true" : "false") << "\n"
                   << "    include particle advection: "
                   << (m_flag_particle_motion ? "true" : "false") << "\n"
                   << "    include coalescence: "
                   << (m_flag_droplet_merge ? "true" : "false") << "\n"
                   << "    replenish particles: " << (m_reuse_particles ? "true" : "false") << "\n"
                   << "    number of substeps (phase change): " << m_num_substeps_phase_shift << "\n"
                   << "    initial phase change relaxation: "
                   << (m_init_relaxation ? "true" : "false") << "\n";
    if (m_init_relaxation) {
        amrex::Print()  << "    initial phase change relaxation time: "
                        << m_init_relaxation_time << "\n";
    }

}

void DropletMoist::InitParticles ( const int a_lev, UniqueFabPtr& a_nodal_z_coords )
{
    BL_PROFILE("DropletMoist::InitParticles()");

    m_droplet_container->SeedParticles(a_lev, zero, a_nodal_z_coords);

    amrex::Print() << "Initialized "
                   << m_droplet_container->NumberOfParticlesAtLevel(a_lev)
                   << " super-droplets at level " << a_lev
                   << " in super-droplets humidity_in model.\n";
}

void DropletMoist::ReloadParticles ( ParGDBBase*  , const std::string& a_restart_path )
{
    BL_PROFILE("DropletMoist::ReloadParticles()");

    amrex::Print() << "Reading in " << m_name << " particle data from restart file.\n";

    m_droplet_container->Restart(a_restart_path, m_name);
    m_droplet_container->Redistribute();
    m_from_restart = true;

    amrex::Print() << "Restarted "
                   << m_droplet_container->NumDroplets()
                   << " super-droplets representing "
                   << m_droplet_container->TotalNumberOfParticles()
                   << " particles in super-droplets humidity_in model.\n";
}

void DropletMoist::FinishSetup (const int& a_lev,
                                     MultiFab& a_conserved,
                                     const Vector<UniqueFabPtr>& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::FinishSetup()");
    const int lev = a_lev;
    if (lev == 0 && !m_from_restart) {
        for (int k = 0; k <= m_droplet_container->finestLevel(); ++k) {
            m_droplet_container->ScaleMultiplicityByDensity(*m_mic_fabs[k][MicVar_Droplet::rho], k);
        }
        SetActiveLevel(lev);
    }
    if (lev == 0) {
        m_droplet_container->Redistribute();
        if (!m_from_restart) {
            m_droplet_container->AdjustParticlesAtLevelBoundary();
        }
    }

    const bool relax = !m_from_restart &&
                       m_flag_phase_shift && m_init_relaxation;
    if (relax) {
        phaseTransfer(m_init_relaxation_time, a_nodal_z_coords, lev);
    }

    fillCloudRainWater(*a_nodal_z_coords[lev]);
    fillFrozenWater(*a_nodal_z_coords[lev]);
    fillTotalWater();

    if (!m_from_restart) {
        for ( MFIter mfi(a_conserved); mfi.isValid(); ++mfi) {
            const auto& box = mfi.tilebox();
            auto cons_states_view = a_conserved.array(mfi);
            auto qcloud_view = m_mic_fabs[lev][MicVar_Droplet::q_c]->array(mfi);
            auto qrain_view = m_mic_fabs[lev][MicVar_Droplet::q_r]->array(mfi);
            auto qice_view = m_mic_fabs[lev][MicVar_Droplet::q_i]->array(mfi);
            auto qgraup_view = m_mic_fabs[lev][MicVar_Droplet::q_g]->array(mfi);
            auto qsnow_view = m_mic_fabs[lev][MicVar_Droplet::q_s]->array(mfi);
            ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                cons_states_view(i,j,k,RhoMoist2_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qcloud_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist3_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qice_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist4_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qrain_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist5_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qsnow_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist6_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qgraup_view(i,j,k);
            });
        }
    }

    fillCloudSpecies(*a_nodal_z_coords[lev]);
    fillTotalSpecies();

    if (!m_from_restart) {
        for (int is = m_kind_start; is < m_num_kinds; is++) {
            for ( MFIter mfi(a_conserved); mfi.isValid(); ++mfi) {
                const auto& box = mfi.tilebox();
                auto cons_states_view = a_conserved.array(mfi);
                auto qcloud_view = m_mic_fabs[lev][s_cloud_slot(is,m_kind_start)]->array(mfi);
                auto cloud_water_comp = q_cloud_slot(is,m_kind_start);
                ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    cons_states_view(i,j,k,cloud_water_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qcloud_view(i,j,k);
                });
            }
        }
    }

    if (relax && !m_no_feedback) {
        Transfer_Micro_to_State(a_conserved);
    }

    return;
}

