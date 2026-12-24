#include <iomanip>
#include <limits>
#include "AtmSim_Constants.H"

#include "ATMSIM.H"
#include "AtmSim_DeriveFields.H"
#include "AtmSim_MoistUtils.H"
#include "AtmSim_MicrophysicsConstants.H"

using namespace amrex;

void
ATMSIM::tally_integrated_quantities (double time)
{
    BL_PROFILE("ATMSIM::tally_integrated_quantities()");

    if (sample_point_obj) {
        drive_line_sampler(*sample_point_obj);
    }
    if (sample_line_obj) {
        drive_line_sampler(*sample_line_obj);
    }

    if (verbose <= 0)
      return;

    Real mass_single;

    Real mass_multi = zero;
    Real rhotheta_multi = zero;
    Real scalar_multi = zero;
    Real moisture_multi = zero;

    bool local = true;

    auto& map_scale_x0 = *mapfac[0][MapFactorField::m_x];
    auto& map_scale_y0 = *mapfac[0][MapFactorField::m_y];
    auto&  dJ0 = *jacobian_cc[0];

    mass_single = densWeightedSumMF(0,vars_next[0][Vars::cons],ConsDensity_comp,dJ0,map_scale_x0,map_scale_y0,false,local);

    for (int lev = 0; lev <= finest_level; lev++) {
        auto& mfx = *mapfac[lev][MapFactorField::m_x];
        auto& mfy = *mapfac[lev][MapFactorField::m_y];
        auto&  dJ = *jacobian_cc[lev];
        mass_multi += densWeightedSumMF(lev,vars_next[lev][Vars::cons],ConsDensity_comp,dJ,mfx,mfy,true);
    }

    Real rhotheta_single = densWeightedSumMF(0,vars_next[0][Vars::cons], RhoPotTemp_comp,dJ0,map_scale_x0,map_scale_y0,false);
    Real scalar_single = densWeightedSumMF(0,vars_next[0][Vars::cons],RhoTracer_comp,dJ0,map_scale_x0,map_scale_y0,false);
    Real moisture_single = zero;
    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
        for (int comp_offset(0); comp_offset<n_moist_total_comps; ++comp_offset) {
            moisture_single += densWeightedSumMF(0,vars_next[0][Vars::cons],RhoMoist1_comp+comp_offset,dJ0,map_scale_x0,map_scale_y0,false);
        }
    }

    for (int lev = 0; lev <= finest_level; lev++) {
        auto& mfx = *mapfac[lev][MapFactorField::m_x];
        auto& mfy = *mapfac[lev][MapFactorField::m_y];
        auto&  dJ = *jacobian_cc[lev];
        rhotheta_multi += densWeightedSumMF(lev,vars_next[lev][Vars::cons], RhoPotTemp_comp,dJ,mfx,mfy,true);
        scalar_multi += densWeightedSumMF(lev,vars_next[lev][Vars::cons],RhoTracer_comp,dJ,mfx,mfy,true);
        if (solveConfig.moist_physics_kind != MoistureScheme::None) {
            int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
            for (int comp_offset(0); comp_offset<n_moist_total_comps; ++comp_offset) {
                moisture_multi += densWeightedSumMF(lev,vars_next[lev][Vars::cons],RhoMoist1_comp+comp_offset,dJ,mfx,mfy,true);
            }
        }
    }

    Orientation zlo(Direction::z, Orientation::low);
    const bool eb_layer_active = eb_sfc_layer_on();
    const Real surface_fallback = eb_layer_active ? std::numeric_limits<Real>::quiet_NaN() : zero;
    Real xy_mean_friction_vel = surface_fallback;
    Real xy_mean_temp_scale = surface_fallback;
    Real xy_mean_mo_len  = surface_fallback;
    if ((m_SurfaceLayer[zlo] != nullptr) && (NumDataLogs() > 0) && !eb_layer_active) {
        xy_mean_friction_vel = m_SurfaceLayer[zlo]->sfc_sum_reduce(0, *m_SurfaceLayer[zlo]->get_u_scale(0));
        xy_mean_temp_scale = m_SurfaceLayer[zlo]->sfc_sum_reduce(0, *m_SurfaceLayer[zlo]->get_t_scale(0));
        xy_mean_mo_len  = m_SurfaceLayer[zlo]->sfc_sum_reduce(0, *m_SurfaceLayer[zlo]->get_mo_len(0));

        const Box& domain = geom[0].Domain();
        const Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));
        xy_mean_friction_vel /= slab_area;
        xy_mean_temp_scale /= slab_area;
        xy_mean_mo_len  /= slab_area;
    }

    Real pseudo_incomp_drift = -one;
    for (int lev = 0; lev <= finest_level; lev++) {
        if (solveConfig.compressibility_mode[lev] != CompressionMode::BasePressureWeighted) { continue; }
        const bool has_finer_level = (lev < finest_level);
        if (has_finer_level && (!fine_mask[lev+1] ||
                         fine_mask[lev+1]->boxArray()        != grids[lev] ||
                         fine_mask[lev+1]->DistributionMap() != dmap[lev]))
        {
            fine_mask[lev+1] = std::make_unique<MultiFab>(grids[lev], dmap[lev], 1, 0);
            fill_cover_mask(lev+1, *fine_mask[lev+1]);
        }
        auto const& s_arr  = vars_next[lev][Vars::cons].const_arrays();
        auto const& base_view_arr  = background_state[lev].const_arrays();
        auto const& jacobian_arr = jacobian_cc[lev]->const_arrays();
        auto const  field_view_arr  = has_finer_level ? fine_mask[lev+1]->const_arrays() : MultiArray4<Real const>{};
        Real level_drift = ParReduce(TypeList<ReduceOpMax>{}, TypeList<Real>{},
                                   vars_next[lev][Vars::cons], IntVect(0),
        [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept -> GpuTuple<Real>
        {
            if (jacobian_arr[b](i,j,k) <= zero) { return { zero }; }
            if (has_finer_level && field_view_arr[b](i,j,k) == zero) { return { zero }; }
            const Real rt0 = base_view_arr[b](i,j,k,ReferenceProfile::base_density_comp) * base_view_arr[b](i,j,k,ReferenceProfile::base_theta_comp);
            return { std::abs(s_arr[b](i,j,k,RhoPotTemp_comp) - rt0) / rt0 };
        });
        ParallelDescriptor::ReduceRealMax(level_drift);
        if (verbose > 1) {
            Print() << std::setprecision(std::numeric_limits<Real>::max_digits10) << " PI DRIFT at level " << lev << " = " << level_drift << '\n';
        }
        pseudo_incomp_drift = std::max(pseudo_incomp_drift, level_drift);
    }

    Vector<Real> packed_sums = {mass_single,rhotheta_single,scalar_single,moisture_single};
    packed_sums.insert(packed_sums.end(), {mass_multi,rhotheta_multi,scalar_multi,moisture_multi});
    const int packed_count = static_cast<int>(packed_sums.size());
    Real zero_dev = zero;
#ifdef AMREX_LAZY
    Lazy::QueueReduction([=]() mutable {
#endif
    ParallelDescriptor::ReduceRealSum(
        packed_sums.data(), packed_count, ParallelDescriptor::IOProcessorNumber());

      if (ParallelDescriptor::IOProcessor()) {
        int i = 0;
        mass_single = packed_sums[i++];
        rhotheta_single = packed_sums[i++];
        scalar_single = packed_sums[i++];
        moisture_single = packed_sums[i++];
        mass_multi = packed_sums[i++];
        rhotheta_multi = packed_sums[i++];
        scalar_multi = packed_sums[i++];
        moisture_multi = packed_sums[i++];

        const int total_digits = std::numeric_limits<Real>::max_digits10;

        Print() << '\n';
        Print() << "TIME= " << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << std::left << time << '\n';
        if (finest_level ==  0) {
           Print() << std::setprecision(total_digits) << " MASS       = " << mass_single << '\n';
           Print() << std::setprecision(total_digits) << " RHO POTTEMP  = " << rhotheta_single << '\n';
           if (solveConfig.transport_passive) { Print() << std::setprecision(total_digits) << " RHO SCALAR = " << scalar_single << '\n'; }
           if (solveConfig.moist_physics_kind != MoistureScheme::None) { Print() << std::setprecision(total_digits) << " RHO QTOTAL = " << moisture_single << '\n'; }
        } else {
           Print() << std::setprecision(total_digits) << " MASS       SL/ML = " << mass_single << " " << mass_multi << '\n';
           Print() << std::setprecision(total_digits) << " RHO POTTEMP  SL/ML = " << rhotheta_single << " " << rhotheta_multi << '\n';
           if (solveConfig.transport_passive) { Print() << std::setprecision(total_digits) << " RHO SCALAR SL/ML = " << scalar_single << " " << scalar_multi << '\n'; }
           if (solveConfig.moist_physics_kind != MoistureScheme::None) { Print() << std::setprecision(total_digits) << " RHO QTOTAL SL/ML = " << moisture_single << " " << moisture_multi << '\n'; }
        }
        if (pseudo_incomp_drift >= zero) {
           Print() << std::setprecision(total_digits) << " PI DRIFT   = " << pseudo_incomp_drift
                   << "  (max |rho pottemp - rho0 theta_lowest| / (rho0 theta_lowest))" << '\n';
        }

        if (NumDataLogs() > 0)
        {
            int n_d = 0;
            std::ostream& profile_log1 = DataLog(n_d);
            if (profile_log1.good()) {
                if (time == zero_dev) {
                    profile_log1 << std::setw(data_field_width) << "          time";
                    profile_log1 << std::setw(data_field_width) << "          u_scale";
                    profile_log1 << std::setw(data_field_width) << "          tstar_mf";
                    profile_log1 << std::setw(data_field_width) << "          mo_len";
                    profile_log1 << std::endl;
                }

              profile_log1 << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time;
              profile_log1 << std::setw(data_field_width) << std::setprecision(data_field_precision)  << xy_mean_friction_vel;
              profile_log1 << std::setw(data_field_width) << std::setprecision(data_field_precision)  << xy_mean_temp_scale;
              profile_log1 << std::setw(data_field_width) << std::setprecision(data_field_precision)  << xy_mean_mo_len;
              profile_log1 << std::endl;
            }
        }
      }
#ifdef AMREX_LAZY
    });
#endif
}

void
ATMSIM::tally_derived_quantities (double time)
{
    if (verbose <= 0 || CountDerivedLogs() <= 0) return;

    int lev = 0;

    AMREX_ALWAYS_ASSERT(lev == 0);

    auto& map_scale_x0 = *mapfac[0][MapFactorField::m_x];
    auto& map_scale_y0 = *mapfac[0][MapFactorField::m_y];
    auto&  dJ0 = *jacobian_cc[0];


    MultiFab mf_cc_velocity(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(1,1,1));
    mf_cc_velocity.setVal(0.);

    average_face_to_cellcenter(mf_cc_velocity,0,
                               Array<const MultiFab*,3>{&vars_next[lev][Vars::xvel],
                                                        &vars_next[lev][Vars::yvel],
                                                        &vars_next[lev][Vars::zvel]});
    mf_cc_velocity.FillBoundary(geom[lev].periodicity());

    if (!geom[lev].isPeriodic(0) || !geom[lev].isPeriodic(1) || !geom[lev].isPeriodic(2)) {
        amrex::Warning("Ghost cells outside non-periodic physical boundaries are not filled -- vel set to 0 there");
    }

    MultiFab rho_weighted_speed_sq(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(0,0,0));
    MultiFab unweighted_speed_sq(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(0,0,0));
    MultiFab     enstrophy_sq(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(1,1,1));
    MultiFab        theta_field(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(0,0,0));

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(unweighted_speed_sq, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto& src_fab = mf_cc_velocity[mfi];

        auto& speed_sq_fab = unweighted_speed_sq[mfi];
        derived::derive_magvel_sq(bx, speed_sq_fab, 0, 1, src_fab, (*z_phys_center[lev])[mfi], Geom(lev),
                                 static_cast<Real>(t_new[0]), nullptr, lev);

        auto& enstrophy_sq_fab = enstrophy_sq[mfi];
        derived::derive_enstrophy_sq(bx, enstrophy_sq_fab, 0, 1, src_fab, (*z_phys_center[lev])[mfi], Geom(lev),
                                    static_cast<Real>(t_new[0]), nullptr, lev,
                                    &(*mapfac[lev][MapFactorField::m_x])[mfi],
                                    &(*mapfac[lev][MapFactorField::m_y])[mfi]);
    }

    MultiFab::Copy(rho_weighted_speed_sq, unweighted_speed_sq, 0, 0, 1, 0);

    MultiFab::Multiply(rho_weighted_speed_sq, vars_next[lev][Vars::cons], 0, 0, 1, 0);

    MultiFab::Copy(theta_field, vars_next[lev][Vars::cons], RhoPotTemp_comp, 0, 1, 0);

    MultiFab::Divide(theta_field, vars_next[lev][Vars::cons], ConsDensity_comp, 0, 1, 0);

    Real  unweighted_mean = densWeightedSumMF(lev, unweighted_speed_sq, 0, dJ0, map_scale_x0, map_scale_y0, false);
    Real  rho_weighted_mean = densWeightedSumMF(lev, rho_weighted_speed_sq, 0, dJ0, map_scale_x0, map_scale_y0, false);
    Real enstrophy_sq_mean = densWeightedSumMF(lev, enstrophy_sq,     0, dJ0, map_scale_x0, map_scale_y0, false);
    Real   theta_vol_avg = densWeightedSumMF(lev, theta_field,        0, dJ0, map_scale_x0, map_scale_y0, false);

    MultiFab volume(grids[lev], dmap[lev], 1, 0);
    auto const& dx = geom[lev].CellSizeArray();
    Real zone_volume  = dx[0]*dx[1]*dx[2];
    volume.setVal(zone_volume);
    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
        MultiFab::Multiply(volume, *jacobian_cc[lev], 0, 0, 1, 0);
    }
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(volume, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& tbx  = mfi.tilebox();
        auto dst        = volume.array(mfi);
        const auto& mfx = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const auto& mfy = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            dst(i,j,k) /= (mfx(i,j,0)*mfy(i,j,0));
        });
    }
    Real vol = volume.sum();

     unweighted_mean /= vol;
     rho_weighted_mean /= vol;
    enstrophy_sq_mean /= vol;
      theta_vol_avg /= vol;

    const int packed_count = 4;
    Real foo[packed_count] = {unweighted_mean,rho_weighted_mean,enstrophy_sq_mean,theta_vol_avg};
    Real zero_dev = zero;
#ifdef AMREX_LAZY
    Lazy::QueueReduction([=]() mutable {
#endif
    ParallelDescriptor::ReduceRealSum(
        foo, packed_count, ParallelDescriptor::IOProcessorNumber());

      if (ParallelDescriptor::IOProcessor()) {
        int i = 0;
        unweighted_mean  = foo[i++];
        rho_weighted_mean  = foo[i++];
        enstrophy_sq_mean = foo[i++];
          theta_vol_avg = foo[i++];

        std::ostream& record_log_derived = DerivedDataLogStream(0);

        if (time == zero_dev) {
            record_log_derived << std::setw(data_field_width) << "          time";
            record_log_derived << std::setw(data_field_width) << "         velsq";
            record_log_derived << std::setw(data_field_width) << "     rho_velsq";
            record_log_derived << std::setw(data_field_width) << "     enstrophy";
            record_log_derived << std::setw(data_field_width) << "         pottemp";
            record_log_derived << std::endl;
        }
        record_log_derived << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time;
        record_log_derived << std::setw(data_field_width) << std::setprecision(data_field_precision)  <<  unweighted_mean;
        record_log_derived << std::setw(data_field_width) << std::setprecision(data_field_precision)  <<  rho_weighted_mean;
        record_log_derived << std::setw(data_field_width) << std::setprecision(data_field_precision)  << enstrophy_sq_mean;
        record_log_derived << std::setw(data_field_width) << std::setprecision(data_field_precision)  <<   theta_vol_avg;
        record_log_derived << std::endl;

      }
#ifdef AMREX_LAZY
    });
#endif
}

void
ATMSIM::tally_energy_quantities (double time)
{
    if ( (verbose <= 0) || (energy_log_list.size() < 1) ) { return; }

    int lev = 0;

    auto& map_scale_x0 = *mapfac[0][MapFactorField::m_x];
    auto& map_scale_y0 = *mapfac[0][MapFactorField::m_y];
    auto&  dJ0 = *jacobian_cc[0];

    AMREX_ALWAYS_ASSERT(lev == 0);

    bool local = true;


    MultiFab mf_cc_velocity(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(1,1,1));
    mf_cc_velocity.setVal(0.);

    average_face_to_cellcenter(mf_cc_velocity,0,
                               Array<const MultiFab*,3>{&vars_next[lev][Vars::xvel],
                                                        &vars_next[lev][Vars::yvel],
                                                        &vars_next[lev][Vars::zvel]});
    mf_cc_velocity.FillBoundary(geom[lev].periodicity());

    if (!geom[lev].isPeriodic(0) || !geom[lev].isPeriodic(1) || !geom[lev].isPeriodic(2)) {
        amrex::Warning("Ghost cells outside non-periodic physical boundaries are not filled -- vel set to 0 there");
    }

    MultiFab col_mass_mf  (grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(0,0,0));
    MultiFab total_energy(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(0,0,0));

    auto const& dx = geom[lev].CellSizeArray();
    auto const  prob_lo = geom[lev].ProbLoArray();
    bool moist_enabled = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const MoistureSlots moisture_comp_ids = solveConfig.humid_indices;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(col_mass_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();

        const Array4<Real>& cell_vel_arr     = mf_cc_velocity.array(mfi);
        const Array4<Real>& total_mass_arr   = col_mass_mf.array(mfi);
        const Array4<Real>& total_energy_arr = total_energy.array(mfi);
        const Array4<const Real>& cell_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
        const Array4<const Real>& z_field_view    = (z_phys_center[lev]) ? z_phys_center[lev]->const_array(mfi) :
                                                                Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real Qv = zero, Ql = zero, Qi = zero;
            if (moist_enabled) { FetchMoistureSpecies(i, j, k, cell_state_arr, Qv, Ql, Qi, moisture_comp_ids); }
            Real Qt   = Qv + Ql + Qi;
            Real DryDensity = cell_state_arr(i,j,k,ConsDensity_comp);
            Real TotalDensity = DryDensity * (one + Qt);
            Real Temp = getTempFromRhoRhoTheta(DryDensity, cell_state_arr(i,j,k,RhoPotTemp_comp), Qv);
            Real TKE  = half_value * ( cell_vel_arr(i,j,k,0)*cell_vel_arr(i,j,k,0)
                              + cell_vel_arr(i,j,k,1)*cell_vel_arr(i,j,k,1)
                              + cell_vel_arr(i,j,k,2)*cell_vel_arr(i,j,k,2) );
            Real k_frac = (z_field_view) ? z_field_view(i,j,k) : prob_lo[2] + (Real(k) + half_value)*dx[2];

            Real Cv   = dry_spheat - R_d;
            Real Cvv  = vapor_spheat - R_v;
            Real E0v  = L_v - R_v*water_triple_temp;
            Real E0s  = latent_fusion;

            total_mass_arr(i,j,k)   = TotalDensity;
            total_energy_arr(i,j,k) = DryDensity * ( (Cv + Cvv*Qv + liquid_spheat*Ql + ice_spheat*Qi)*(Temp - water_triple_temp)
                                           + Qv*E0v - Qi*E0s
                                           + (one + Qt)*TKE + (one + Qt)*GRAVITY_ACCEL*k_frac );

        });

    }

    Real  total_mass_mean   = densWeightedSumMF(lev, col_mass_mf  , 0, dJ0, map_scale_x0, map_scale_y0, false, local);
    Real  total_energy_mean = densWeightedSumMF(lev, total_energy, 0, dJ0, map_scale_x0, map_scale_y0, false, local);

    MultiFab volume(grids[lev], dmap[lev], 1, 0);
    Real zone_volume  = dx[0]*dx[1]*dx[2];
    volume.setVal(zone_volume);
    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
        MultiFab::Multiply(volume, *jacobian_cc[lev], 0, 0, 1, 0);
    }
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(volume, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& tbx  = mfi.tilebox();
        auto dst        = volume.array(mfi);
        const auto& mfx = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const auto& mfy = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            dst(i,j,k) /= (mfx(i,j,0)*mfy(i,j,0));
        });
    }
    Real vol = volume.sum();

    total_mass_mean   /= vol;
    total_energy_mean /= vol;

    const int packed_count = 2;
    Real foo[packed_count] = {total_mass_mean,total_energy_mean};
    Real zero_dev = zero;
#ifdef AMREX_LAZY
    Lazy::QueueReduction([=]() mutable {
#endif
    ParallelDescriptor::ReduceRealSum(
        foo, packed_count, ParallelDescriptor::IOProcessorNumber());

      if (ParallelDescriptor::IOProcessor()) {
        int i = 0;
        total_mass_mean   = foo[i++];
        total_energy_mean = foo[i++];

        std::ostream& record_log_energy = *energy_log_list[0];

        if (time == zero_dev) {
            record_log_energy << std::setw(data_field_width) << "          time";
            record_log_energy << std::setw(data_field_width) << "      col_mass_mf";
            record_log_energy << std::setw(data_field_width) << "    total_energy";
            record_log_energy << std::endl;
        }
        record_log_energy << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time;
        record_log_energy << std::setw(data_field_width) << std::setprecision(data_field_precision)  << total_mass_mean;
        record_log_energy << std::setw(data_field_width) << std::setprecision(data_field_precision)  << total_energy_mean;
        record_log_energy << std::endl;

      }
#ifdef AMREX_LAZY
    });
#endif
}

void
ATMSIM::tally_acoustic_energy (double time)
{
    if (!do_acoustic_record) { return; }

    BL_PROFILE("ATMSIM::tally_acoustic_energy()");

    const MoistureSlots moisture_comp_ids = solveConfig.humid_indices;
    const auto reference_velocity = acoustic_ref_drift;

    Real pot_energy_sum  = zero;
    Real kin_energy_sum  = zero;
    Real heat_energy_sum = zero;
    Real pressure_pert_sum  = zero;
    Real vol     = zero;

    const bool theta_forcing_on    = solveConfig.user_rhotheta_forcing;
    const bool spatial   = solveConfig.spatial_rhotheta_source;
    const bool primitive_forcing = solveConfig.forcing_on_primitive_vars;

    for (int lev = 0; lev <= finest_level; lev++)
    {
        MultiFab mf_cc_velocity(grids[lev], dmap[lev], AMREX_SPACEDIM, 0);
        average_face_to_cellcenter(mf_cc_velocity,0,
                                   Array<const MultiFab*,3>{&vars_next[lev][Vars::xvel],
                                                            &vars_next[lev][Vars::yvel],
                                                            &vars_next[lev][Vars::zvel]});

        MultiFab ea(grids[lev], dmap[lev], 5, 0);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(ea, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();

            const Array4<Real>&       energy_terms_arr     = ea.array(mfi);
            const Array4<const Real>& cell_vel_arr = mf_cc_velocity.const_array(mfi);
            const Array4<const Real>& cell_state_arr   = vars_next[lev][Vars::cons].const_array(mfi);
            const Array4<const Real>& reference_state_arr   = background_state[lev].const_array(mfi);
            const Array4<const Real>  src_cell_view    = (theta_forcing_on) ? rhotheta_forcing[lev]->const_array(mfi)
                                                            : Array4<const Real>{};

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real qv    = (moisture_comp_ids.qv >= 0) ? cell_state_arr(i,j,k,moisture_comp_ids.qv)/cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                Real p     = getPressureFromRhoTheta(cell_state_arr(i,j,k,RhoPotTemp_comp), qv);
                Real r0    = reference_state_arr(i,j,k,ReferenceProfile::base_density_comp);
                Real p0    = reference_state_arr(i,j,k,ReferenceProfile::pbase_comp);
                Real sound_speed_sq  = Gamma * p0 / r0;
                Real pp    = p - p0;
                Real up    = cell_vel_arr(i,j,k,0) - reference_velocity[0];
                Real vp    = cell_vel_arr(i,j,k,1) - reference_velocity[1];
                Real wp    = cell_vel_arr(i,j,k,2) - reference_velocity[2];

                energy_terms_arr(i,j,k,0) = half_value * pp * pp / (r0 * sound_speed_sq);
                energy_terms_arr(i,j,k,1) = half_value * r0 * (up*up + vp*vp + wp*wp);

                Real theta_src_val = zero;
                if (theta_forcing_on) {
                    theta_src_val = (spatial) ? src_cell_view(i,j,k) : src_cell_view(0,0,k);
                    if (!primitive_forcing) { theta_src_val /= cell_state_arr(i,j,k,ConsDensity_comp); }
                }
                energy_terms_arr(i,j,k,2) = pp * theta_src_val / reference_state_arr(i,j,k,ReferenceProfile::base_theta_comp);
                energy_terms_arr(i,j,k,3) = pp;
                energy_terms_arr(i,j,k,4) = one;
            });
        }

        auto& mfx = *mapfac[lev][MapFactorField::m_x];
        auto& mfy = *mapfac[lev][MapFactorField::m_y];
        auto&  dJ = *jacobian_cc[lev];
        pot_energy_sum += densWeightedSumMF(lev, ea, 0, dJ, mfx, mfy, true, true);
        kin_energy_sum += densWeightedSumMF(lev, ea, 1, dJ, mfx, mfy, true, true);
        heat_energy_sum += densWeightedSumMF(lev, ea, 2, dJ, mfx, mfy, true, true);
        pressure_pert_sum  += densWeightedSumMF(lev, ea, 3, dJ, mfx, mfy, true, true);
        vol     += densWeightedSumMF(lev, ea, 4, dJ, mfx, mfy, true, true);
    }

    Real surf_pressure_rate = zero;
    {
        const int klo = geom[0].Domain().smallEnd(2);
        MultiFab ps(grids[0], dmap[0], 1, 0);
        ps.setVal(zero);
        for (MFIter mfi(ps, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box bx = mfi.tilebox();
            if (bx.smallEnd(2) > klo) { continue; }
            bx.setBig(2, klo);
            const Array4<Real>&       surf_pressure_arr   = ps.array(mfi);
            const Array4<const Real>& cell_state_arr = vars_next[0][Vars::cons].const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real qv = (moisture_comp_ids.qv >= 0) ? cell_state_arr(i,j,k,moisture_comp_ids.qv)/cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                surf_pressure_arr(i,j,k) = getPressureFromRhoTheta(cell_state_arr(i,j,k,RhoPotTemp_comp), qv);
            });
        }
        if (acoustic_ps_earlier && acoustic_ps_earlier->boxArray() == grids[0] &&
            acoustic_ps_earlier->DistributionMap() == dmap[0] && time > acoustic_ps_earlier_time)
        {
            MultiFab dps(grids[0], dmap[0], 1, 0);
            MultiFab::Copy(dps, ps, 0, 0, 1, 0);
            MultiFab::Subtract(dps, *acoustic_ps_earlier, 0, 0, 1, 0);
            dps.abs(0, 1);
            const Box& dom = geom[0].Domain();
            const Real col_total = Real(dom.length(0)) * Real(dom.length(1));
            surf_pressure_rate = dps.sum(0) / (col_total * Real(time - acoustic_ps_earlier_time));
        }
        acoustic_ps_earlier = std::make_unique<MultiFab>(grids[0], dmap[0], 1, 0);
        MultiFab::Copy(*acoustic_ps_earlier, ps, 0, 0, 1, 0);
        acoustic_ps_earlier_time = time;
    }

    const int packed_count = 5;
    Real foo[packed_count] = {pot_energy_sum,kin_energy_sum,heat_energy_sum,pressure_pert_sum,vol};
#ifdef AMREX_LAZY
    Lazy::QueueReduction([=]() mutable {
#endif
    ParallelDescriptor::ReduceRealSum(
        foo, packed_count, ParallelDescriptor::IOProcessorNumber());

      if (ParallelDescriptor::IOProcessor()) {
        pot_energy_sum = foo[0];
        kin_energy_sum = foo[1];
        heat_energy_sum = foo[2];
        const Real pressure_pert_mean = foo[3] / foo[4];

        std::ostream& record_log_acoustic = *acoustic_energy_stream;

        if (time == double(0)) {
            record_log_acoustic << "#" << std::setw(data_field_width-1) << "time";
            record_log_acoustic << std::setw(data_field_width) << "Ea_pot";
            record_log_acoustic << std::setw(data_field_width) << "Ea_kin";
            record_log_acoustic << std::setw(data_field_width) << "Ea_tot";
            record_log_acoustic << std::setw(data_field_width) << "P_heat";
            record_log_acoustic << std::setw(data_field_width) << "p_mean";
            record_log_acoustic << std::setw(data_field_width) << "surf_pressure_rate";
            record_log_acoustic << std::endl;
        }
        record_log_acoustic << std::setw(data_field_width) << std::setprecision(time_fmt_digits) << time;
        record_log_acoustic << std::setw(data_field_width) << std::setprecision(data_field_precision)  << pot_energy_sum;
        record_log_acoustic << std::setw(data_field_width) << std::setprecision(data_field_precision)  << kin_energy_sum;
        record_log_acoustic << std::setw(data_field_width) << std::setprecision(data_field_precision)  << pot_energy_sum + kin_energy_sum;
        record_log_acoustic << std::setw(data_field_width) << std::setprecision(data_field_precision)  << heat_energy_sum;
        record_log_acoustic << std::setw(data_field_width) << std::setprecision(data_field_precision)  << pressure_pert_mean;
        record_log_acoustic << std::setw(data_field_width) << std::setprecision(data_field_precision)  << surf_pressure_rate;
        record_log_acoustic << std::endl;

      }
#ifdef AMREX_LAZY
    });
#endif
}

Real
ATMSIM::cloud_coverage (double  )
{
    BL_PROFILE("ATMSIM::cloud_coverage()");

    int lev = 0;
    MultiFab qc(vars_next[lev][Vars::cons],make_alias,RhoMoist2_comp,1);

    int direction = 2;
    Box const& domain = geom[lev].Domain();

    auto const& cond_water_view = qc.const_arrays();

    auto cloud_flag_plane = ReduceToPlane<ReduceOpMax,int>(direction, domain, qc,
         [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) -> int
         {
             if (cond_water_view[box_no](i,j,k) > 0) {
                 return 1;
             } else {
                 return 0;
             }
         });

    auto* p = cloud_flag_plane.dataPtr();

    Long numpts = cloud_flag_plane.numPts();

    AMREX_ASSERT(numpts < Long(std::numeric_limits<int>::max));

    if (ParallelDescriptor::UseGpuAwareMpi()) {
        ParallelDescriptor::ReduceIntMax(p,static_cast<int>(numpts));
    } else {
        Gpu::PinnedVector<int> hv(numpts);
        Gpu::copyAsync(Gpu::deviceToHost, p, p+numpts, hv.data());
        Gpu::streamSynchronize();
        ParallelDescriptor::ReduceIntMax(hv.data(),static_cast<int>(numpts));
        Gpu::copyAsync(Gpu::hostToDevice, hv.data(), hv.data()+numpts, p);
        Gpu::streamSynchronize();
    }

    Long cloudy_count = cloud_flag_plane.template sum<RunOn::Device>(0);


    Real column_total = Real(cloud_flag_plane.box().d_numPts());

    Real cloud_cover = cloudy_count / column_total;

    return cloud_cover;
}

Vector<const MultiFab*>
ATMSIM::sampler_volfrac_mf () const
{
    Vector<const MultiFab*> open_fraction_by_level(vars_next.size(), nullptr);
    if (solveConfig.terrain_mode == TerrainKind::EB ||
        solveConfig.terrain_mode == TerrainKind::BodyForcing) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            open_fraction_by_level[lev] = &EBFactory(lev).getVolFrac();
        }
    }
    return open_fraction_by_level;
}

Vector<const MultiFab*>
ATMSIM::sampler_ground_mf (const LineProbeSet& line_sampler_ref)
{
    Vector<const MultiFab*> ground_by_level(vars_next.size(), nullptr);
    if (line_sampler_ref.wants_ground()) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            ground_by_level[lev] = &station_floor_mf(lev);
        }
    }
    return ground_by_level;
}

void
ATMSIM::drive_line_sampler (LineProbeSet& line_sampler_ref)
{
    const int nlev = static_cast<int>(vars_next.size());
    Vector<Vector<MultiFab*>> sgs_stress_lev(nlev);
    Vector<MultiFab*> heatflux_lev(nlev, nullptr);
    Vector<int> has_prognostic_tke(nlev, 0);
    Vector<MultiFab*> center_z_lev(nlev, nullptr);
    Vector<MultiFab*> node_z_lev(nlev, nullptr);
    for (int lev = 0; lev < nlev; ++lev) {
        has_prognostic_tke[lev] = solveConfig.turbSettings[lev].has_tke_field ? 1 : 0;
        if (lev < static_cast<int>(z_phys_center.size())) { center_z_lev[lev] = z_phys_center[lev].get(); }
        if (lev < static_cast<int>(z_phys_nd.size())) { node_z_lev[lev] = z_phys_nd[lev].get(); }
        if (lev < static_cast<int>(Tau.size())) {
            for (const auto& tau : Tau[lev]) {
                sgs_stress_lev[lev].push_back(tau.get());
            }
        }
        if (lev < static_cast<int>(subfilter_hfx3_lev.size())) {
            heatflux_lev[lev] = subfilter_hfx3_lev[lev].get();
        }
    }
    const MultiFab* terrain_nd = line_sampler_ref.wants_ground() ? &station_floor_mf(0) : nullptr;
    const Vector<const MultiFab*> ground_by_level = sampler_ground_mf(line_sampler_ref);
    const Vector<const MultiFab*> open_fraction_by_level = sampler_volfrac_mf();
    line_sampler_ref.dump_coords(z_phys_center, z_phys_nd, geom, terrain_nd, ground_by_level, open_fraction_by_level);
    line_sampler_ref.get_probe_data(geom, vars_next, sgs_stress_lev, heatflux_lev, has_prognostic_tke,
                            center_z_lev, node_z_lev, terrain_nd, open_fraction_by_level, ground_by_level);
    line_sampler_ref.dump_probe_data(t_new, istep, ref_ratio, geom);
}

bool
ATMSIM::interval_action_due (int nstep, double time, double level_timestep, int action_step_gap, double action_time_gap,
                            double action_begin_time)
{
  if (time < action_begin_time - 0.01 * amrex::max(level_timestep, 0.0)) {
    return false;
  }

  bool interval_hit = (action_step_gap > 0 && nstep % action_step_gap == 0);

  bool period_hit = false;
  if (action_time_gap > zero) {
    const int num_per_old = static_cast<int>(amrex::Math::floor((time - level_timestep) / action_time_gap));
    const int num_per_new = static_cast<int>(amrex::Math::floor((time) / action_time_gap));

    if (num_per_old != num_per_new) {
      period_hit = true;
    }
  }

  return interval_hit || period_hit;
}
