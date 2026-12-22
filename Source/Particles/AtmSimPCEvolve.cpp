#include <ATMSIMPC.H>


#include <AtmSim_IndexMap.H>
#include <AtmSim_Constants.H>
#include <ATMSIM_STATE_LAW.H>
#include <ATMSIM_TerrainCoordMap.H>
#include <AMReX_TracerParticle_mod_K.H>

using namespace amrex;

void ATMSIMPC::StepParticles ( int                                        a_lev,
                              double                                     a_lev_timestep,
                              Vector<Vector<MultiFab>>&                  a_flow_fields,
                              const Vector<std::unique_ptr<MultiFab>>&   a_nodal_z_coords )
{
    BL_PROFILE("ATMSIMPCPC::StepParticles()");

    AMREX_ALWAYS_ASSERT(OnSameGrids(a_lev, a_flow_fields[a_lev][Vars::cons]) &&
                        OnSameGrids(a_lev, *a_nodal_z_coords[a_lev]));

    if (m_verbose > 0) {
        Long np_total = 0;
        int finest = m_gdb->finestLevel();
        amrex::Print() << "[" << m_name << "] Evolving particles on level " << a_lev
                       << ": ";
        for (int lev = 0; lev <= finest; lev++) {
            Long level_particle_count = NumberOfParticlesAtLevel(lev, true, true);
            ParallelDescriptor::ReduceLongSum(level_particle_count);
            amrex::Print() << "L" << lev << "=" << level_particle_count;
            if (lev < finest) { amrex::Print() << " "; }
            np_total += level_particle_count;
        }
        amrex::Print() << " (total=" << np_total << ")\n";
    }

    if (m_transport_by_flow) {
        MultiFab* xvel_face_ptr( &a_flow_fields[a_lev][Vars::xvel] );
        TransportByFlow( xvel_face_ptr, a_lev, a_lev_timestep, a_nodal_z_coords[a_lev] );
    }

    if (m_transport_by_gravity) {
        TransportByGravity( a_lev, a_lev_timestep, a_nodal_z_coords[a_lev] );
    }

    if (a_lev == 0) {
        Redistribute(0, 0);
    } else {
        RelocateOutOfRangeParticles(a_lev);
    }

    SampleParticleTemperature( a_flow_fields[a_lev][Vars::cons], a_lev, a_lev_timestep, a_nodal_z_coords[a_lev] );

    return;
}

void ATMSIMPC::TransportByFlow ( MultiFab*                        a_mac_velocity,
                             int                              a_lev,
                             double                           a_step_size,
                             const std::unique_ptr<MultiFab>& a_height_field )
{
    BL_PROFILE("ATMSIMPCPC::AdvectWithUmac()");
    AMREX_ASSERT(OK(a_lev, a_lev, a_mac_velocity[0].nGrow()-1));
    AMREX_ASSERT(a_lev >= 0 && a_lev < GetParticles().size());

    AMREX_D_TERM(AMREX_ASSERT(a_mac_velocity[0].nGrow() >= 1);,
                 AMREX_ASSERT(a_mac_velocity[1].nGrow() >= 1);,
                 AMREX_ASSERT(a_mac_velocity[2].nGrow() >= 1););

    AMREX_D_TERM(AMREX_ASSERT(!a_mac_velocity[0].contains_nan());,
                 AMREX_ASSERT(!a_mac_velocity[1].contains_nan());,
                 AMREX_ASSERT(!a_mac_velocity[2].contains_nan()););

    const auto      strttime = amrex::second();
    const Geometry& geom = m_gdb->Geom(a_lev);
    const auto plo = geom.ProbLoArray();
    const auto dxi = geom.InvCellSizeArray();
    const Box&  dom = geom.Domain();
    const int   k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);

    Vector<std::unique_ptr<MultiFab> > raii_umac(AMREX_SPACEDIM);
    Vector<MultiFab*> umac_pointer(AMREX_SPACEDIM);
    if (OnSameGrids(a_lev, a_mac_velocity[0]))
    {
        for (int i = 0; i < AMREX_SPACEDIM; i++) {
            umac_pointer[i] = &a_mac_velocity[i];
        }
    }
    else
    {
        for (int i = 0; i < AMREX_SPACEDIM; i++)
        {
            IntVect ng = a_mac_velocity[i].nGrowVect();
            raii_umac[i] = std::make_unique<MultiFab>
                (convert(m_gdb->ParticleBoxArray(a_lev), IntVect::TheDimensionVector(i)),
                 m_gdb->ParticleDistributionMap(a_lev), a_mac_velocity[i].nComp(), ng);
            umac_pointer[i] = raii_umac[i].get();
            umac_pointer[i]->ParallelCopy(a_mac_velocity[i],0,0,a_mac_velocity[i].nComp(),ng,ng);
        }
    }

    bool z_domain_periodic = (geom.isPeriodic(2));

    const bool transport_by_gravity = m_transport_by_gravity;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (ParIterType pti(*this, a_lev); pti.isValid(); ++pti)
    {
        int grid    = pti.index();
        auto& ptile = ParticlesAt(a_lev, pti);
        auto& aos  = ptile.GetArrayOfStructs();
        auto& soa  = ptile.GetStructOfArrays();
        const int n = aos.numParticles();
        auto *p_pbox = aos().data();

        Array<ParticleReal*,AMREX_SPACEDIM> vel_comp_ptrs;
        vel_comp_ptrs[0] = soa.GetRealData(AtmSimParticlesRealIdx::vx).data();
        vel_comp_ptrs[1] = soa.GetRealData(AtmSimParticlesRealIdx::vy).data();
        vel_comp_ptrs[2] = soa.GetRealData(AtmSimParticlesRealIdx::vz).data();

        const FArrayBox* fab[AMREX_SPACEDIM] = { AMREX_D_DECL(&((*umac_pointer[0])[grid]),
                                                              &((*umac_pointer[1])[grid]),
                                                              &((*umac_pointer[2])[grid])) };

        GpuArray<Array4<const Real>, AMREX_SPACEDIM>
            const umacarr {{AMREX_D_DECL((*fab[0]).array(),
                                         (*fab[1]).array(),
                                         (*fab[2]).array() )}};

        auto zheight_fn = (*a_height_field)[grid].array();

        ParallelFor(n, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }

            auto interp_fluid_velocity = [&] (const ParticleType& q, ParticleReal* vel)
            {
                int pk = int(amrex::Math::floor((q.pos(AMREX_SPACEDIM-1) - plo[AMREX_SPACEDIM-1])
                                                * dxi[AMREX_SPACEDIM-1]));
                if (pk - 1 < zheight_fn.begin[2] || pk + 2 >= zheight_fn.end[2]) {
                    vel[0] = 0; vel[1] = 0; vel[2] = 0;
                } else {
                    mac_interpolate(q, plo, dxi, umacarr, vel);
                    if (amrex::isnan(vel[0]) || amrex::isnan(vel[1]) || amrex::isnan(vel[2])) {
                        vel[0] = 0; vel[1] = 0; vel[2] = 0;
                    }
                }
            };

            auto enforce_floor_bound = [&] (ParticleType& q)
            {
                if (!z_domain_periodic) {
                    if (q.pos(AMREX_SPACEDIM-1) < plo[AMREX_SPACEDIM-1]) {
                        q.pos(AMREX_SPACEDIM-1) = plo[AMREX_SPACEDIM-1]
                                                + Real(0.2) / dxi[AMREX_SPACEDIM-1];
                    }
                }
            };

            const Real x0 = static_cast<Real>(p.pos(0));
            const Real y0 = static_cast<Real>(p.pos(1));
            const Real zeta_initial = static_cast<Real>(p.pos(AMREX_SPACEDIM-1));
            const Real z_phys_start = static_cast<Real>(ATMSIM::ParticleCoordMap::height_from_zeta(
                x0, y0, zeta_initial, plo, dxi, zheight_fn));

            ParticleReal v[AMREX_SPACEDIM];
            interp_fluid_velocity(p, v);

            ParticleType p_h = p;
            const Real x_h = x0 + static_cast<Real>(Real(0.5)*a_step_size*v[0]);
            const Real y_h = y0 + static_cast<Real>(Real(0.5)*a_step_size*v[1]);
            const Real z_h = z_phys_start + static_cast<Real>(Real(0.5)*a_step_size*v[2]);
            p_h.pos(0) = static_cast<ParticleReal>(x_h);
            p_h.pos(1) = static_cast<ParticleReal>(y_h);
            p_h.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                ATMSIM::ParticleCoordMap::coord_from_height(x_h, y_h, z_h, plo, dxi, zheight_fn, k_max));
            enforce_floor_bound(p_h);
            interp_fluid_velocity(p_h, v);

            const Real x_n = x0 + static_cast<Real>(a_step_size*v[0]);
            const Real y_n = y0 + static_cast<Real>(a_step_size*v[1]);
            const Real z_n = z_phys_start + static_cast<Real>(a_step_size*v[2]);
            p.pos(0) = static_cast<ParticleReal>(x_n);
            p.pos(1) = static_cast<ParticleReal>(y_n);
            p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                ATMSIM::ParticleCoordMap::coord_from_height(x_n, y_n, z_n, plo, dxi, zheight_fn, k_max));
            enforce_floor_bound(p);

            vel_comp_ptrs[0][i] = static_cast<ParticleReal>(v[0]);
            vel_comp_ptrs[1][i] = static_cast<ParticleReal>(v[1]);
            if (!transport_by_gravity) { vel_comp_ptrs[2][i] = static_cast<ParticleReal>(v[2]); }
        });
    }

    if (m_verbose > 1)
    {
        auto stoptime = amrex::second() - strttime;

#ifdef AMREX_LAZY
        Lazy::QueueReduction( [=] () mutable {
#endif
                ParallelReduce::Max(stoptime, ParallelContext::IOProcessorNumberSub(),
                                    ParallelContext::CommunicatorSub());

                Print() << "ATMSIMPC::TransportByFlow() time: " << stoptime << '\n';
#ifdef AMREX_LAZY
        });
#endif
    }
}

void ATMSIMPC::TransportByGravity (int                              a_lev,
                               double                           a_step_size,
                               const std::unique_ptr<MultiFab>& a_height_field)
{
    BL_PROFILE("ATMSIMPC::TransportByGravity()");
    AMREX_ASSERT(a_lev >= 0 && a_lev < GetParticles().size());

    const auto      strttime = amrex::second();
    const Geometry& geom = m_gdb->Geom(a_lev);
    const auto plo = geom.ProbLoArray();
    const auto dxi = geom.InvCellSizeArray();
    const Box&  dom = geom.Domain();
    const int   k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);

    bool z_domain_periodic = (geom.isPeriodic(2));

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (ParIterType pti(*this, a_lev); pti.isValid(); ++pti)
    {
        int grid    = pti.index();
        auto& ptile = ParticlesAt(a_lev, pti);
        auto& aos  = ptile.GetArrayOfStructs();
        auto& soa  = ptile.GetStructOfArrays();
        const int n = aos.numParticles();
        auto *p_pbox = aos().data();

        auto vz_lane_ptr = soa.GetRealData(AtmSimParticlesRealIdx::vz).data();

        auto zheight_fn = (*a_height_field)[grid].array();

        ParallelFor(n, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }

            ParticleReal v = vz_lane_ptr[i];

            ParticleReal settling_speed = Real(5.0);
            ParticleReal gravitational_accel = GRAVITY_ACCEL;
            ParticleReal drag = GRAVITY_ACCEL * (v * std::abs(v)) / (settling_speed*settling_speed);

            ParticleReal half_step_dt = half_value * a_step_size;

            vz_lane_ptr[i] -= (gravitational_accel + drag) * half_step_dt;

            {
                const Real x0 = static_cast<Real>(p.pos(0));
                const Real y0 = static_cast<Real>(p.pos(1));
                const Real z_phys_start = static_cast<Real>(ATMSIM::ParticleCoordMap::height_from_zeta(
                    x0, y0, static_cast<Real>(p.pos(AMREX_SPACEDIM-1)), plo, dxi, zheight_fn));
                const Real z_phys_next = z_phys_start + static_cast<Real>(a_step_size * vz_lane_ptr[i]);
                p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                    ATMSIM::ParticleCoordMap::coord_from_height(x0, y0, z_phys_next, plo, dxi, zheight_fn, k_max));
            }

            if (!z_domain_periodic) {
                if (p.pos(AMREX_SPACEDIM-1) < plo[AMREX_SPACEDIM-1]) {
                    p.pos(AMREX_SPACEDIM-1) = plo[AMREX_SPACEDIM-1]
                                            + Real(0.2) / dxi[AMREX_SPACEDIM-1];
                }
            }

            vz_lane_ptr[i] -= (gravitational_accel + drag) * half_step_dt;
        });
    }

    if (m_verbose > 1)
    {
        auto stoptime = amrex::second() - strttime;

#ifdef AMREX_LAZY
        Lazy::QueueReduction( [=] () mutable {
#endif
                ParallelReduce::Max(stoptime, ParallelContext::IOProcessorNumberSub(),
                                    ParallelContext::CommunicatorSub());

                Print() << "ATMSIMPC::TransportByGravity() time: " << stoptime << '\n';
#ifdef AMREX_LAZY
        });
#endif
    }
}

void ATMSIMPC::SampleParticleTemperature (const MultiFab&                  a_cons_state,
                                int                              a_lev,
                                double                            ,
                                const std::unique_ptr<MultiFab>& a_height_field )
{
    BL_PROFILE("ATMSIMPCPC::SampleParticleTemperature()");
    AMREX_ASSERT(a_lev >= 0 && a_lev < GetParticles().size());

    const auto strttime = amrex::second();
    const Geometry& geom = m_gdb->Geom(a_lev);
    const auto plo = geom.ProbLoArray();
    const auto dxi = geom.InvCellSizeArray();

    MultiFab temperature_mf(a_cons_state.boxArray(), a_cons_state.DistributionMap(), 1, a_cons_state.nGrowVect());
    temperature_mf.setVal(zero);
    for ( MFIter mfi(a_cons_state); mfi.isValid(); ++mfi) {
        const Box bx_tile = mfi.growntilebox(1);
        auto states_view = a_cons_state.const_array(mfi);
        auto abs_temp_array  = temperature_mf.array(mfi);
        ParallelFor( bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            const Real rho = states_view(i,j,k,ConsDensity_comp);
            abs_temp_array(i,j,k) = (rho > zero) ? getTempFromRhoRhoTheta(rho, states_view(i,j,k,RhoPotTemp_comp))
                                             : zero;
        });
    }
    temperature_mf.FillBoundary(geom.periodicity());

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (ParIterType pti(*this, a_lev); pti.isValid(); ++pti)
    {
        int grid    = pti.index();
        auto& ptile = ParticlesAt(a_lev, pti);
        auto& aos  = ptile.GetArrayOfStructs();
        auto& soa  = ptile.GetStructOfArrays();
        const int n = aos.numParticles();
        auto *p_pbox = aos().data();

        auto* T_ptr = soa.GetRealData(AtmSimParticlesRealIdx::temperature).data();
        auto temp_fab_view  = temperature_mf.array(grid);

        auto zheight_fn = (*a_height_field)[grid].array();

        ParallelFor(n, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }

            ParticleReal temperature = 0;
            int pk = int(amrex::Math::floor((p.pos(AMREX_SPACEDIM-1) - plo[AMREX_SPACEDIM-1])
                                            * dxi[AMREX_SPACEDIM-1]));
            if (pk >= zheight_fn.begin[2] && pk + 2 < zheight_fn.end[2]) {
                cic_interpolate( p, plo, dxi, temp_fab_view, &temperature, 1 );
            }
            T_ptr[i] = temperature;
        });
    }

    if (m_verbose > 1)
    {
        auto stoptime = amrex::second() - strttime;

#ifdef AMREX_LAZY
        Lazy::QueueReduction( [=] () mutable {
#endif
                ParallelReduce::Max(stoptime, ParallelContext::IOProcessorNumberSub(),
                                    ParallelContext::CommunicatorSub());

                Print() << "ATMSIMPC::SampleParticleTemperature() time: " << stoptime << '\n';
#ifdef AMREX_LAZY
        });
#endif
    }
}

