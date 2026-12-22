#include <stdio.h>
#include <algorithm>
#include <array>
#include <limits>
#include <fstream>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Reduce.H>
#include <AMReX_String.H>
#include <cmath>
#include "AtmSim_NumConst.H"
#include "ATMSIM_CloudDropPC.H"


using namespace amrex;
using namespace CloudDropPCDefn;
using DropConstTileData = typename CloudDropPC::ParticleTileType::ConstParticleTileDataType;

Vector<std::string> CloudDropPC::varNames () const
{
    BL_PROFILE("ATMSIMPCPC::varNames()");
    amrex::Vector<std::string> retval = {   AMREX_D_DECL("xvel","yvel","zvel"),
                                            "particle_mass",
                                            "temperature",
                                            "radius",
                                            "droplet_weight",
                                            "term_fall_vel",
                                            "uid" };
    for (int i = 0; i < m_num_aerosol_kinds; i++) {
        retval.push_back(std::string("aerosol_mass_"+getEnumNameString(m_aerosol_material[i]->m_name)));
    }
    for (int i = 0; i < m_num_kinds; i++) {
        retval.push_back(std::string("species_mass_"+getEnumNameString(m_species_material[i]->m_name)));
    }
    retval.push_back("freeze_temp");
    retval.push_back("a");
    retval.push_back("c");
    retval.push_back("m_accreted_liq");
    retval.push_back("monomer_number_field");
    return retval;
}

Vector<std::string> CloudDropPC::meshFieldLabels () const
{
    BL_PROFILE("ATMSIMPCPC::varNames()");
    amrex::Vector<std::string> retval = { AMREX_D_DECL("mass_flux_x",
                                                       "mass_flux_y",
                                                       "mass_flux_z"),
                                          "number_density",
                                          "sd_number_density",
                                          "mass_density",
                                          "radius",
                                          ("mass_density_"+getEnumNameString(m_species_material[m_water_slot]->m_name)),
                                          AMREX_D_DECL (
                                              ("mass_flux_x_"+getEnumNameString(m_species_material[m_water_slot]->m_name)),
                                              ("mass_flux_y_"+getEnumNameString(m_species_material[m_water_slot]->m_name)),
                                              ("mass_flux_z_"+getEnumNameString(m_species_material[m_water_slot]->m_name)) ) };
    for (int i = 0; i < m_num_aerosol_kinds; i++) {
        retval.push_back(std::string("aerosol_mass_density_"+getEnumNameString(m_aerosol_material[i]->m_name)));
        retval.push_back(std::string("aerosol_mass_flux_x_"+getEnumNameString(m_aerosol_material[i]->m_name)));
        retval.push_back(std::string("aerosol_mass_flux_y_"+getEnumNameString(m_aerosol_material[i]->m_name)));
        retval.push_back(std::string("aerosol_mass_flux_z_"+getEnumNameString(m_aerosol_material[i]->m_name)));
    }
    for (int i = 0; i < m_num_kinds; i++) {
        retval.push_back(std::string("species_mass_density_"+getEnumNameString(m_species_material[i]->m_name)));
        retval.push_back(std::string("species_mass_flux_x_" +getEnumNameString(m_species_material[i]->m_name)));
        retval.push_back(std::string("species_mass_flux_y_" +getEnumNameString(m_species_material[i]->m_name)));
        retval.push_back(std::string("species_mass_flux_z_" +getEnumNameString(m_species_material[i]->m_name)));
    }
    return retval;
}

void CloudDropPC::WriteStepOutputs ( const int a_step_number,
                                  const int a_lev,
                                  const double a_sim_time,
                                  const bool a_cell_flag,
                                  const MultiFab& a_nodal_z_coords,
                                  const int a_output_digits )
{
    BL_PROFILE("CloudDropPC::WriteStepOutputs()");

    auto total_particle_count = TotalNumberOfParticles();
    auto droplet_counts = static_cast<Real>(NumDroplets());

    constexpr int NUM_BASE_SLOTS = 7;
    constexpr int NUM_REDUCE_SLOTS = NUM_BASE_SLOTS;

    using ReduceTuple = GpuTuple<Real, Real, Real, Real, Real, Real, Real,
                                 Real, Real, Real, Real, Real, Real, Real,
                                 Real, Real, Real, Real, Real, Real, Real,
                                 Real
                                 >;

    ReduceOps<ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMin,
              ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax,
              ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
              ReduceOpSum
              > reduce_ops;

    auto r = ReduceData<Real, Real, Real, Real, Real, Real, Real,
                        Real, Real, Real, Real, Real, Real, Real,
                        Real, Real, Real, Real, Real, Real, Real,
                        Real
                        >(reduce_ops);

    for (int lev = 0; lev <= finestLevel(); ++lev) {
        for (ParConstIterType pti(*this, lev); pti.isValid(); ++pti) {
            const auto& ptd = pti.GetParticleTile().getConstParticleTileData();
            const int np = pti.numParticles();

            reduce_ops.eval(np, r,
                [=] AMREX_GPU_DEVICE (int i) -> ReduceTuple
                {
                    const Real n = static_cast<Real>(ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i]);
                    const Real radius = static_cast<Real>(ptd.m_runtime_rdata[DropRealSoA_RT::radius][i]);
                    const Real mass = static_cast<Real>(ptd.m_rdata[DropRealFields::mass][i]);
                    const Real vx = static_cast<Real>(ptd.m_rdata[DropRealFields::vx][i]);
                    const Real vy = static_cast<Real>(ptd.m_rdata[DropRealFields::vy][i]);
                    const Real vz = static_cast<Real>(ptd.m_rdata[DropRealFields::vz][i]);
                    const Real fall_speed_model = static_cast<Real>(ptd.m_runtime_rdata[DropRealSoA_RT::fall_speed_model][i]);

                    return {
                        radius, n, mass, vx, vy, vz, fall_speed_model,
                        radius, n, mass, vx, vy, vz, fall_speed_model,
                        n * radius, n, n * mass, n * vx, n * vy, n * vz, n * fall_speed_model,
                        n
                    };
                });
        }
    }

    auto hv = r.value(reduce_ops);

    Real lo_par_radius = amrex::get<0>(hv);
    Real lo_multiplic  = amrex::get<1>(hv);
    Real lo_par_mass   = amrex::get<2>(hv);
    Real lo_par_vx     = amrex::get<3>(hv);
    Real lo_par_vy     = amrex::get<4>(hv);
    Real lo_par_vz     = amrex::get<5>(hv);
    Real lo_term_v     = amrex::get<6>(hv);

    Real hi_par_radius = amrex::get<7>(hv);
    Real hi_multiplic  = amrex::get<8>(hv);
    Real hi_par_mass   = amrex::get<9>(hv);
    Real hi_par_vx     = amrex::get<10>(hv);
    Real hi_par_vy     = amrex::get<11>(hv);
    Real hi_par_vz     = amrex::get<12>(hv);
    Real hi_term_v     = amrex::get<13>(hv);

    Real mean_par_radius = amrex::get<14>(hv);
    Real mean_multiplic  = amrex::get<15>(hv);
    Real mean_par_mass   = amrex::get<16>(hv);
    Real mean_par_vx     = amrex::get<17>(hv);
    Real mean_par_vy     = amrex::get<18>(hv);
    Real mean_par_vz     = amrex::get<19>(hv);
    Real mean_term_v     = amrex::get<20>(hv);



    std::array<Real, NUM_REDUCE_SLOTS> lo_vals = {lo_par_radius, lo_multiplic, lo_par_mass,
                                lo_par_vx, lo_par_vy, lo_par_vz, lo_term_v
                               };
    std::array<Real, NUM_REDUCE_SLOTS> hi_vals = {hi_par_radius, hi_multiplic, hi_par_mass,
                                hi_par_vx, hi_par_vy, hi_par_vz, hi_term_v
                               };
    std::array<Real, NUM_REDUCE_SLOTS> total_vals = {mean_par_radius, mean_multiplic, mean_par_mass,
                                mean_par_vx, mean_par_vy, mean_par_vz, mean_term_v
                               };

    ParallelDescriptor::ReduceRealMin(lo_vals.data(), NUM_REDUCE_SLOTS);
    ParallelDescriptor::ReduceRealMax(hi_vals.data(), NUM_REDUCE_SLOTS);
    ParallelDescriptor::ReduceRealSum(total_vals.data(), NUM_REDUCE_SLOTS);

    lo_par_radius = lo_vals[0]; lo_multiplic = lo_vals[1]; lo_par_mass = lo_vals[2];
    lo_par_vx = lo_vals[3]; lo_par_vy = lo_vals[4]; lo_par_vz = lo_vals[5];
    lo_term_v = lo_vals[6];

    hi_par_radius = hi_vals[0]; hi_multiplic = hi_vals[1]; hi_par_mass = hi_vals[2];
    hi_par_vx = hi_vals[3]; hi_par_vy = hi_vals[4]; hi_par_vz = hi_vals[5];
    hi_term_v = hi_vals[6];

    mean_par_radius = total_vals[0]; mean_multiplic = total_vals[1]; mean_par_mass = total_vals[2];
    mean_par_vx = total_vals[3]; mean_par_vy = total_vals[4]; mean_par_vz = total_vals[5];
    mean_term_v = total_vals[6];


    if (total_particle_count > 0) {
        mean_par_mass /= total_particle_count;
        mean_par_radius /= total_particle_count;
        mean_multiplic /= droplet_counts;
        mean_par_vx /= total_particle_count;
        mean_par_vy /= total_particle_count;
        mean_par_vz /= total_particle_count;
        mean_term_v /= total_particle_count;
    } else {
        lo_par_mass = 0;
        lo_par_radius = 0;
        lo_multiplic = 0;
        lo_par_vx = 0;
        lo_par_vy = 0;
        lo_par_vz = 0;
        lo_term_v = 0;

        hi_par_mass = 0;
        hi_par_radius = 0;
        hi_multiplic = 0;
        hi_par_vx = 0;
        hi_par_vy = 0;
        hi_par_vz = 0;
        hi_term_v = 0;

        mean_par_mass = 0;
        mean_par_radius = 0;
        mean_multiplic = 0;
        mean_par_vx = 0;
        mean_par_vy = 0;
        mean_par_vz = 0;
        mean_term_v = 0;
    }

    std::vector<Real> lo_mass_species(m_num_kinds);
    std::vector<Real> hi_mass_species(m_num_kinds);
    std::vector<Real> mean_mass_species(m_num_kinds);

    auto na = m_num_aerosol_kinds;
    auto ns = m_num_kinds;

    for (int is = 0; is < m_num_kinds; is++) {
        lo_mass_species[is] = ReduceMin( *this,
                                          [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                          { return static_cast<Real>(ptd.m_runtime_rdata[real_species_idx(is,na,ns)][i]); } );
        hi_mass_species[is] = ReduceMax( *this,
                                          [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                          { return static_cast<Real>(ptd.m_runtime_rdata[real_species_idx(is,na,ns)][i]); } );
        mean_mass_species[is] = ReduceSum( *this,
                                          [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                          {
                                              auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                              auto m = ptd.m_runtime_rdata[real_species_idx(is,na,ns)][i];
                                              return static_cast<Real>(n*m);
                                          } );
    }
    ParallelDescriptor::ReduceRealMin(lo_mass_species.data(),m_num_kinds);
    ParallelDescriptor::ReduceRealMax(hi_mass_species.data(),m_num_kinds);
    ParallelDescriptor::ReduceRealSum(mean_mass_species.data(),m_num_kinds);
    for (int is = 0; is < m_num_kinds; is++) {
        if (total_particle_count > 0) {
            mean_mass_species[is] /= total_particle_count;
        } else {
            lo_mass_species[is] = zero;
            hi_mass_species[is] = zero;
            mean_mass_species[is] = zero;
        }
    }

    std::vector<Real> lo_mass_aerosols(m_num_aerosol_kinds);
    std::vector<Real> hi_mass_aerosols(m_num_aerosol_kinds);
    std::vector<Real> mean_mass_aerosols(m_num_aerosol_kinds);

    for (int ia = 0; ia < m_num_aerosol_kinds; ia++) {
        lo_mass_aerosols[ia] = ReduceMin( *this,
                                           [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                           { return static_cast<Real>(ptd.m_runtime_rdata[real_aerosol_idx(ia,na,ns)][i]); } );
        hi_mass_aerosols[ia] = ReduceMax( *this,
                                           [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                           { return static_cast<Real>(ptd.m_runtime_rdata[real_aerosol_idx(ia,na,ns)][i]); } );
        mean_mass_aerosols[ia] = ReduceSum( *this,
                                           [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                           {
                                               auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                               auto m = ptd.m_runtime_rdata[real_aerosol_idx(ia,na,ns)][i];
                                               return static_cast<Real>(n*m);
                                           } );
    }
    ParallelDescriptor::ReduceRealMin(lo_mass_aerosols.data(),m_num_aerosol_kinds);
    ParallelDescriptor::ReduceRealMax(hi_mass_aerosols.data(),m_num_aerosol_kinds);
    ParallelDescriptor::ReduceRealSum(mean_mass_aerosols.data(),m_num_aerosol_kinds);
    for (int ia = 0; ia < m_num_aerosol_kinds; ia++) {
        if (total_particle_count > 0) {
            mean_mass_aerosols[ia] /= total_particle_count;
        } else {
            lo_mass_aerosols[ia] = zero;
            hi_mass_aerosols[ia] = zero;
            mean_mass_aerosols[ia] = zero;
        }
    }

    if (total_particle_count > 0) {
        Print() << "CloudDropPC(" << m_name << ") attributes (min, max, avg):\n"
                << "    mass [kg]: "
                << lo_par_mass << ", " << hi_par_mass << ", " << mean_par_mass << "\n"
                << "    radius [m]: "
                << lo_par_radius << ", " << hi_par_radius << ", " << mean_par_radius << "\n"
                << "    droplet_weight: "
                << lo_multiplic << ", " << hi_multiplic << ", " << mean_multiplic << "\n"
                << "    velocity components [m/s]:\n"
                << "        x: "
                << lo_par_vx << ", " << hi_par_vx << ", " << mean_par_vx << "\n"
                << "        y: "
                << lo_par_vy << ", " << hi_par_vy << ", " << mean_par_vy << "\n"
                << "        z: "
                << lo_par_vz << ", " << hi_par_vz << ", " << mean_par_vz << "\n"
                << "    terminal velocity [m/s]: "
                << lo_term_v << ", " << hi_term_v << ", " << mean_term_v << "\n";

        Print() << "    species masses [kg]:\n";
        for (int is = 0; is < m_num_kinds; is++) {
            Print() << "        " << getEnumNameString(m_species_material[is]->m_name)
                    << ": "
                    << lo_mass_species[is] << ", " << hi_mass_species[is] << ", " << mean_mass_species[is] << "\n";
        }
        Print() << "    aerosol masses [kg]:\n";
        for (int ia = 0; ia < m_num_aerosol_kinds; ia++) {
            Print() << "        " << getEnumNameString(m_aerosol_material[ia]->m_name)
                    << ": "
                    << lo_mass_aerosols[ia] << ", " << hi_mass_aerosols[ia] << ", " << mean_mass_aerosols[ia] << "\n";
        }
    }

    if (m_ice_slot >= 0) {

        auto ice_index = m_ice_slot;

        auto lo_par_freeze_temp = ReduceMin( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      { return ptd.m_runtime_rdata[real_ice_freeze_temp_idx(na,ns)][i]; } );

        auto hi_par_freeze_temp = ReduceMax( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      { return ptd.m_runtime_rdata[real_ice_freeze_temp_idx(na,ns)][i]; } );

        auto mean_par_freeze_temp = ReduceSum( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      {
                                          auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                          auto val = ptd.m_runtime_rdata[real_ice_freeze_temp_idx(na,ns)][i];
                                          return n*val;
                                      } );

        auto lo_par_a_axis   = ReduceMin( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      { return ptd.m_runtime_rdata[real_ice_a_axis_idx(na,ns)][i]; } );

        auto hi_par_a_axis   = ReduceMax( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      { return ptd.m_runtime_rdata[real_ice_a_axis_idx(na,ns)][i]; } );

        auto mean_par_a_axis   = ReduceSum( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      {
                                          auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                          auto val = ptd.m_runtime_rdata[real_ice_a_axis_idx(na,ns)][i];
                                          return n*val;
                                      } );

        auto lo_par_c_axis   = ReduceMin( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      { return ptd.m_runtime_rdata[real_ice_c_axis_idx(na,ns)][i]; } );

        auto hi_par_c_axis   = ReduceMax( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      { return ptd.m_runtime_rdata[real_ice_c_axis_idx(na,ns)][i]; } );

        auto mean_par_c_axis   = ReduceSum( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      {
                                          auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                          auto val = ptd.m_runtime_rdata[real_ice_c_axis_idx(na,ns)][i];
                                          return n*val;
                                      } );

        auto lo_par_density = ReduceMin( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      {
                                          return ice_particle_density( ptd.m_runtime_rdata[real_ice_a_axis_idx(na,ns)][i],
                                                          ptd.m_runtime_rdata[real_ice_c_axis_idx(na,ns)][i],
                                                          ptd.m_runtime_rdata[real_species_idx(ice_index,na,ns)][i]);
                                      } );

        auto hi_par_density = ReduceMax( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      {
                                          return ice_particle_density( ptd.m_runtime_rdata[real_ice_a_axis_idx(na,ns)][i],
                                                          ptd.m_runtime_rdata[real_ice_c_axis_idx(na,ns)][i],
                                                          ptd.m_runtime_rdata[real_species_idx(ice_index,na,ns)][i]);
                                      } );

        auto mean_par_density = ReduceSum( *this,
                                      [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                      {
                                          auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                          auto val = ice_particle_density(ptd.m_runtime_rdata[real_ice_a_axis_idx(na,ns)][i],
                                                           ptd.m_runtime_rdata[real_ice_c_axis_idx(na,ns)][i],
                                                           ptd.m_runtime_rdata[real_species_idx(ice_index,na,ns)][i]);
                                          return n*val;
                                      } );

        auto lo_par_rime_mass = ReduceMin( *this,
                                        [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                        { return ptd.m_runtime_rdata[real_ice_rime_mass_idx(na,ns)][i]; } );

        auto hi_par_rime_mass = ReduceMax( *this,
                                        [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                        { return ptd.m_runtime_rdata[real_ice_rime_mass_idx(na,ns)][i]; } );

        auto mean_par_rime_mass = ReduceSum( *this,
                                        [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                        {
                                            auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                            auto val = ptd.m_runtime_rdata[real_ice_rime_mass_idx(na,ns)][i];
                                            return n*val;
                                        } );

        auto lo_par_monomer_count = ReduceMin( *this,
                                        [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                        { return ptd.m_runtime_rdata[real_ice_monomer_count_idx(na,ns)][i]; } );

        auto hi_par_monomer_count = ReduceMax( *this,
                                        [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                        { return ptd.m_runtime_rdata[real_ice_monomer_count_idx(na,ns)][i]; } );

        auto mean_par_monomer_count = ReduceSum( *this,
                                        [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                        {
                                            auto n = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                            auto val = ptd.m_runtime_rdata[real_ice_monomer_count_idx(na,ns)][i];
                                            return n*val;
                                        } );

        ParallelDescriptor::ReduceRealMin(&lo_par_freeze_temp,1);
        ParallelDescriptor::ReduceRealMin(&lo_par_a_axis,1);
        ParallelDescriptor::ReduceRealMin(&lo_par_c_axis,1);
        ParallelDescriptor::ReduceRealMin(&lo_par_density,1);
        ParallelDescriptor::ReduceRealMin(&lo_par_rime_mass,1);
        ParallelDescriptor::ReduceRealMin(&lo_par_monomer_count,1);

        ParallelDescriptor::ReduceRealMax(&hi_par_freeze_temp,1);
        ParallelDescriptor::ReduceRealMax(&hi_par_a_axis,1);
        ParallelDescriptor::ReduceRealMax(&hi_par_c_axis,1);
        ParallelDescriptor::ReduceRealMax(&hi_par_density,1);
        ParallelDescriptor::ReduceRealMax(&hi_par_rime_mass,1);
        ParallelDescriptor::ReduceRealMax(&hi_par_monomer_count,1);

        ParallelDescriptor::ReduceRealSum(&mean_par_freeze_temp,1);
        ParallelDescriptor::ReduceRealSum(&mean_par_a_axis,1);
        ParallelDescriptor::ReduceRealSum(&mean_par_c_axis,1);
        ParallelDescriptor::ReduceRealSum(&mean_par_density,1);
        ParallelDescriptor::ReduceRealSum(&mean_par_rime_mass,1);
        ParallelDescriptor::ReduceRealSum(&mean_par_monomer_count,1);

        if (total_particle_count > 0) {
            mean_par_freeze_temp /= total_particle_count;
            mean_par_a_axis /= total_particle_count;
            mean_par_c_axis /= total_particle_count;
            mean_par_density /= total_particle_count;
            mean_par_rime_mass /= total_particle_count;
            mean_par_monomer_count /= total_particle_count;
        } else {

            lo_par_freeze_temp = 0;
            lo_par_a_axis = 0;
            lo_par_c_axis = 0;
            lo_par_density = 0;
            lo_par_rime_mass = 0;
            lo_par_monomer_count = 0;

            hi_par_freeze_temp = 0;
            hi_par_a_axis = 0;
            hi_par_c_axis = 0;
            hi_par_density = 0;
            hi_par_rime_mass = 0;
            hi_par_monomer_count = 0;

            mean_par_freeze_temp = 0;
            mean_par_a_axis = 0;
            mean_par_c_axis = 0;
            mean_par_density = 0;
            mean_par_rime_mass = 0;
            mean_par_monomer_count = 0;
        }

        if (total_particle_count > 0) {
            Print() << "    freezing temperature [K]: "
                    << lo_par_freeze_temp << ", " << hi_par_freeze_temp << ", " << mean_par_freeze_temp << "\n"
                    << "    eq. radius [m]: "
                    << lo_par_a_axis << ", " << hi_par_a_axis << ", " << mean_par_a_axis << "\n"
                    << "    polar. radius [m]: "
                    << lo_par_c_axis << ", " << hi_par_c_axis << ", " << mean_par_c_axis << "\n"
                    << "    apparent ice density [kg/m^3]: "
                    << lo_par_density << ", " << hi_par_density << ", " << mean_par_density << "\n"
                    << "    rime mass [kg]: "
                    << lo_par_rime_mass << ", " << hi_par_rime_mass << ", " << mean_par_rime_mass << "\n"
                    << "    num. primary crystals: "
                    << lo_par_monomer_count << ", " << hi_par_monomer_count << ", " << mean_par_monomer_count << "\n";
        }
    }


    Long unconverged_particle_count = m_num_nonconverged_drops;
    m_num_nonconverged_drops = 0;
    ParallelDescriptor::ReduceLongSum( &unconverged_particle_count, 1 );

    if (unconverged_particle_count > 0) {
        Print() << "CloudDropPC::MassChange(): Warning - "
                << unconverged_particle_count
                << " particles did not converge.\n";
    }

    if (a_cell_flag && (total_particle_count > 0)) {
        auto eff_radius_lo = lo_par_radius;
        auto eff_radius_hi = hi_par_radius;
        for (int ia = 0; ia < m_num_kinds; ia++) {
            const auto rho = m_species_material[ia]->m_mass_density;
            auto eff_radius_lo_species = std::cbrt( lo_mass_species[ia] / (sphere_volume_factor*rho) );
            if ((eff_radius_lo_species < eff_radius_lo) && (eff_radius_lo_species > Real(1.0e-10))) { eff_radius_lo = eff_radius_lo_species; }
        }
        for (int ia = 0; ia < m_num_aerosol_kinds; ia++) {
            const auto rho = m_aerosol_material[ia]->m_mass_density;
            auto eff_radius_lo_aerosol = std::cbrt( lo_mass_aerosols[ia] / (sphere_volume_factor*rho) );
            if ((eff_radius_lo_aerosol < eff_radius_lo) && (eff_radius_lo_aerosol > Real(1.0e-10))) { eff_radius_lo = eff_radius_lo_aerosol; }
        }
        WriteSizeDistributions( a_step_number, a_lev, eff_radius_lo, eff_radius_hi, a_nodal_z_coords, a_output_digits );
        amrex::ignore_unused(a_sim_time);
    }
}

void CloudDropPC::WriteSizeDistributions ( const int a_step_number,
                                           const int a_lev,
                                           const ParticleReal a_rad_lower,
                                           const ParticleReal a_rad_upper,
                                           const MultiFab& a_nodal_z_coords,
                                           const int a_output_digits )
{
    BL_PROFILE("CloudDropPC::WriteSizeDistributions()");
    int Nr = m_distribution_bin_count;

    const Geometry& geom = m_gdb->Geom(a_lev);
    const auto dxi = geom.InvCellSizeArray();

    const ParticleReal cell_volume_recip = m_nonuniform_dz
                                       ? static_cast<ParticleReal>(one / typicalCellVolume(a_lev, a_nodal_z_coords))
                                       : dxi[0]*dxi[1]*dxi[2];
    const ParticleReal bin_size_recip
        = one / (  static_cast<ParticleReal>(m_coalescence_block_extent[0])
                 * static_cast<ParticleReal>(m_coalescence_block_extent[1])
                 * static_cast<ParticleReal>(m_coalescence_block_extent[2]) );
    const ParticleReal bin_volume_recip = cell_volume_recip*bin_size_recip;

    Vector<Real> log_radius, total_mass_dist;
    log_radius.resize(Nr);
    total_mass_dist.resize(Nr);

    Vector<Vector<Real>> comp_mass_dist;
    comp_mass_dist.resize(m_num_aerosol_kinds+m_num_kinds);
    std::for_each(comp_mass_dist.begin(), comp_mass_dist.end(),
                  [Nr](Vector<Real>& dist) { dist.resize(Nr); });

    for (int n = 0; n < Nr; n++) {
        log_radius[n] = static_cast<Real>(std::log(a_rad_lower) + n*(std::log(a_rad_upper)-std::log(a_rad_lower))/(Nr-1));
    }

    const auto np = NumDroplets();
    const ParticleReal sigma = m_smoothing_width_base * std::pow(static_cast<ParticleReal>(np), Real(-0.2));
    const ParticleReal lambda = one / (two*sigma*sigma);
    const ParticleReal gamma = one/(std::sqrt(two*PI)*sigma) * bin_volume_recip;

    const auto rho_zface_store = m_species_material[m_water_slot]->m_mass_density;
    const auto na = m_num_aerosol_kinds;
    const auto ns = m_num_kinds;
    const auto water_index = m_water_slot;

    for (int n = 0; n < Nr; n++) {
        const auto lnR = log_radius[n];
        total_mass_dist[n] = ReduceSum(  *this,
                                     [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                     {
                                         int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
                                         auto ni = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                         auto mi = ptd.m_runtime_rdata[real_species_idx(water_index,na,ns)][i];
                                         auto ri = std::cbrt( mi / (sphere_volume_factor*rho_zface_store) );
                                         auto log_radius_i = std::log(ri);
                                         return static_cast<Real>(gamma*ai*ni*mi*std::exp(-lambda*(lnR-log_radius_i)*(lnR-log_radius_i)));
                                     } );
        for (int ia = 0; ia < m_num_aerosol_kinds; ia++) {
            const auto rho = m_aerosol_material[ia]->m_mass_density;
            comp_mass_dist[ia][n] = ReduceSum(*this,
                                            [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                            {
                                                int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
                                                auto ni = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                                auto mi = ptd.m_runtime_rdata[real_aerosol_idx(ia,na,ns)][i];
                                                auto ri = std::cbrt( mi / (sphere_volume_factor*rho) );
                                                auto log_radius_i = std::log(ri);
                                                return static_cast<Real>(gamma*ai*ni*mi*std::exp(-lambda*(lnR-log_radius_i)*(lnR-log_radius_i)));
                                            } );
        }
        for (int ia = m_num_aerosol_kinds; ia < m_num_aerosol_kinds+m_num_kinds; ia++) {
            const int is = ia - m_num_aerosol_kinds;
            const auto rho = m_species_material[is]->m_mass_density;
            comp_mass_dist[ia][n] = ReduceSum(*this,
                                            [=] AMREX_GPU_HOST_DEVICE (const DropConstTileData& ptd, const int i) -> Real
                                            {
                                                int ai = (ptd.m_runtime_idata[DropIntSoA_RT::active][i] > 0) ? 1 : 0;
                                                auto ni = ptd.m_runtime_rdata[DropRealSoA_RT::droplet_weight][i];
                                                auto mi = ptd.m_runtime_rdata[real_species_idx(is,na,ns)][i];
                                                auto ri = std::cbrt( mi / (sphere_volume_factor*rho) );
                                                auto log_radius_i = std::log(ri);
                                                return static_cast<Real>(gamma*ai*ni*mi*std::exp(-lambda*(lnR-log_radius_i)*(lnR-log_radius_i)));
                                            } );
        }
    }

    ParallelDescriptor::ReduceRealSum(total_mass_dist.dataPtr(),Nr);
    for (int ia = 0; ia < comp_mass_dist.size(); ia++) {
        ParallelDescriptor::ReduceRealSum(comp_mass_dist[ia].dataPtr(),Nr);
    }

    std::string dist_file_path = Concatenate(m_name + "_g_lnR_", a_step_number, a_output_digits) + ".txt";
    Print() << "Writing " << dist_file_path << "\n";
    if (ParallelDescriptor::IOProcessor()) {
        std::ofstream outfile;
        outfile.open(dist_file_path.c_str(), std::ios::out|std::ios::trunc);
        if (!outfile.good()) { amrex::FileOpenFailed(dist_file_path); }

        for (int n = 0; n < Nr; n++) {
            outfile << std::exp(log_radius[n])
                    << " " << total_mass_dist[n];
            for (int ia = 0; ia < comp_mass_dist.size(); ia++) {
                outfile << " " << comp_mass_dist[ia][n];
            }
            outfile << "\n";
        }

        outfile.flush();
        outfile.close();
        if (!outfile.good()) { amrex::Abort("problem writing output file"); }
    }
}


Real CloudDropPC::typicalCellVolume ( const int a_lev, const MultiFab& a_nodal_z_coords ) const
{
    BL_PROFILE("CloudDropPC::typicalCellVolume()");
    const auto dx = Geom(a_lev).CellSizeArray();
    ReduceOps<ReduceOpSum> reduce_op;
    ReduceData<Real> reduce_data(reduce_op);
    for (MFIter mfi(a_nodal_z_coords); mfi.isValid(); ++mfi) {
        const Box cbx = amrex::enclosedCells(mfi.validbox());
        const DropCellGeometry zone_volume{dx, a_nodal_z_coords.const_array(mfi), true};
        reduce_op.eval(cbx, reduce_data, [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Real>
        {
            return { zone_volume(i,j,k) };
        });
    }
    Real volume = amrex::get<0>(reduce_data.value(reduce_op));
    ParallelDescriptor::ReduceRealSum(volume);
    const auto num_cells = amrex::convert(a_nodal_z_coords.boxArray(), IndexType::TheCellType()).numPts();
    return volume / static_cast<Real>(num_cells);
}

