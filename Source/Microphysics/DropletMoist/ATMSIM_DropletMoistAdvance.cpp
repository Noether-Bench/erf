#include "AtmSim_IndexMap.H"
#include "ATMSIM_DropletMoist.H"


using namespace amrex;

void DropletMoist::Advance ( const Real& a_step_size,
                                   const int& a_iteration,
                                   const Real&  a_sim_time,
                                   Vector<Vector<MultiFab>>& a_flow_fields,
                                   const Vector<UniqueFabPtr>& a_z,
                                   const FaceBoundaryArr& a_bc )
{
    BL_PROFILE("DropletMoist::Advance()");
    AMREX_ALWAYS_ASSERT((m_active_level >= 0) && (m_active_level < static_cast<int>(m_mic_fabs.size())));

    m_time_step = a_step_size;

    const int current_level = m_active_level;
    const int lev = m_active_level;

    if (current_level == 0) {
        m_droplet_container->SpawnParticles(a_sim_time, a_z[0], m_time_step);
    }

    if (current_level == 0) {
        auto num_particles = m_droplet_container->TotalNumberOfParticles();
        auto num_droplets = m_droplet_container->NumDroplets();
        auto num_droplets_inactive = m_droplet_container->DeactivatedDropletCount();

        amrex::Print() << "DropletMoist: iteration=" << a_iteration+1
                       << ", dt=" << a_step_size <<", evolving "
                       << num_droplets
                       << " super-droplets representing "
                       << num_particles
                       << " particles.\n";

        amrex::Print() << "    Per-level super-droplet counts:";
        for (int l = 0; l <= m_droplet_container->finestLevel(); l++) {
            amrex::Print() << " level " << l << ": "
                           << m_droplet_container->NumberOfParticlesAtLevel(l);
        }
        amrex::Print() << "\n";

        amrex::Print() << "    Number of deactivated super-droplets: "
                       << num_droplets_inactive
                       << " ("
                       << (num_droplets > 0 ? amrex::Real(num_droplets_inactive)/amrex::Real(num_droplets)*100 : 0)
                       << "%).\n";
    }

    int local_mismatch = (m_mic_fabs[lev].empty() ||
                       m_mic_fabs[lev][MicVar_Droplet::rho]->boxArray() != a_flow_fields[current_level][Vars::cons].boxArray()) ? 1 : 0;
    int global_mismatch = local_mismatch;
    ParallelDescriptor::ReduceIntMax(global_mismatch);
    if (global_mismatch > 0) {
        if (local_mismatch > 0) {
            amrex::Warning("DropletMoist::Advance: m_mic_fabs doesn't match level geometry, skipping");
        }
        return;
    }

    if (m_flag_phase_shift) {
        phaseTransfer ( a_step_size, a_z, current_level );
    }

    if (m_flag_particle_motion) {
        m_droplet_container->TransportDroplets ( current_level,
                                            a_sim_time,
                                            a_step_size,
                                            &a_flow_fields[current_level][Vars::xvel],
                                            *(m_mic_fabs[lev][MicVar_Droplet::rho]),
                                            *(m_mic_fabs[lev][MicVar_Droplet::pressure]),
                                            *(m_mic_fabs[lev][MicVar_Droplet::temperature]),
                                            a_z,
                                            a_bc,
                                            m_reuse_particles );
    }

    if (m_flag_droplet_merge) {
        MultiFab moist_density_fab(  m_mic_fabs[lev][MicVar_Droplet::rho]->boxArray(),
                                    m_mic_fabs[lev][MicVar_Droplet::rho]->DistributionMap(),
                                    1,
                                    m_mic_fabs[lev][MicVar_Droplet::rho]->nGrowVect() );
        for ( MFIter mfi(moist_density_fab); mfi.isValid(); ++mfi) {

            Box bx = mfi.tilebox();
            bx.grow(moist_density_fab.nGrowVect());

            auto vapor_arr = m_mic_fabs[lev][MicVar_Droplet::q_v]->const_array(mfi);
            auto rho_fab_view = m_mic_fabs[lev][MicVar_Droplet::rho]->const_array(mfi);
            auto moist_rho_view = moist_density_fab.array(mfi);

            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                         { moist_rho_view(i,j,k) = (1.0+vapor_arr(i,j,k)) * rho_fab_view(i,j,k); } );
        }
        moist_density_fab.FillBoundary();

        m_droplet_container->ApplyCollisions(  current_level,
                                        a_step_size,
                                        *m_mic_fabs[lev][MicVar_Droplet::pressure],
                                        moist_density_fab,
                                        *m_mic_fabs[lev][MicVar_Droplet::temperature],
                                        *m_mic_fabs[lev][MicVar_Droplet::q_v],
                                        a_z );
    }

    m_droplet_container->replenish( current_level, a_z, a_iteration, a_step_size, m_reuse_particles );
}

void DropletMoist::WriteStepOutputs ( const int& a_step_number,
                                       const Real& a_sim_time,
                                       const Vector<UniqueFabPtr>& a_z,
                                       const int a_output_digits )
{
    const bool emit_files = (m_diagnostics_interval > 0) && (a_step_number % m_diagnostics_interval == 0);
    if (!m_size_hist_probes.empty()) { recordDsdProbes(a_step_number, a_sim_time, a_z); }
    m_droplet_container->WriteStepOutputs(a_step_number, 0, a_sim_time, emit_files, *a_z[0], a_output_digits);
}

