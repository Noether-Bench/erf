#include <string>
#include <ATMSIM.H>
#include <ATMSIMPC.H>
#include <ATMSIM_RestartFieldLoader.H>


using namespace amrex;

void ATMSIM::loadTracerInputs ()
{
    ParmParse pp(input_namespace);

    m_tracers_enabled = 0;

    pp.queryAdd(std::string("use_"+AtmSimParticleNames::tracers).c_str(), m_tracers_enabled);

    if (m_tracers_enabled) {
        particleStore.registerName(AtmSimParticleNames::tracers);
    }
    return;
}

void ATMSIM::seedTracers ( ParGDBBase* a_gdb,
                              const Vector<std::unique_ptr<MultiFab>>& a_nodal_z_coords,
                              const double time)
{
    auto& pending_names( particleStore.pendingNames() );

    for (auto it = pending_names.begin(); it != pending_names.end(); ++it) {

        std::string species_key( *it );

        if ( (species_key == AtmSimParticleNames::tracers) && (!particleStore.ContainsSpecies(species_key)) ) {

            AMREX_ASSERT(m_tracers_enabled);
            ATMSIMPC* pc = new ATMSIMPC(a_gdb, AtmSimParticleNames::tracers);
            pc->SeedParticles(time,a_nodal_z_coords[0]);
            if (pc->TotalNumberOfParticles() > 0) {
                amrex::Print() << "Initialized " << pc->TotalNumberOfParticles() << " tracer particles.\n";
            }
            particleStore.insertSpecies(AtmSimParticleNames::tracers, pc);
        }
    }

    if (m_tracers_enabled && particleStore.ContainsSpecies(AtmSimParticleNames::tracers)) {
        pending_names.remove( AtmSimParticleNames::tracers );
    }

    return;
}

void ATMSIM::reloadTracers ( ParGDBBase* a_gdb,
                           const std::string& a_restart_path )
{
    auto& pending_names( particleStore.pendingNames() );

    for (auto it = pending_names.begin(); it != pending_names.end(); ++it) {

        std::string species_key( *it );

        if (species_key == AtmSimParticleNames::tracers)
        {
            AMREX_ASSERT(m_tracers_enabled);
            std::string m_name = AtmSimParticleNames::tracers;
            std::string HeaderFileName(a_restart_path + "/" + m_name + "/Header");
            if (atmsim_checkpoint::path_present_on_io(HeaderFileName)) {
                ATMSIMPC* pc = new ATMSIMPC(a_gdb, m_name);
                pc->Restart(a_restart_path, m_name);
                amrex::Print() << "Restarted " << pc->TotalNumberOfParticles() << " tracer particles.\n";
                particleStore.insertSpecies(m_name, pc);
            }
        }
    }

    if (m_tracers_enabled && particleStore.ContainsSpecies(AtmSimParticleNames::tracers)) {
        pending_names.remove( AtmSimParticleNames::tracers );
    }

    return;
}

void ATMSIM::advanceTracers ( int                                        a_lev,
                          double                                      a_lev_timestep,
                          Vector<Vector<MultiFab>>&                  a_state_new,
                          const Vector<std::unique_ptr<MultiFab>>&   a_nodal_z_coords )
{
    if ( m_tracers_enabled && particleStore.ContainsSpecies(AtmSimParticleNames::tracers) ) {
      particleStore[AtmSimParticleNames::tracers]->StepParticles(  a_lev,
                                                                 a_lev_timestep,
                                                                 a_state_new,
                                                                 a_nodal_z_coords );
    }
    return;
}

