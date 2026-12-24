
#include <ATMSIM.H>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_Constants.H>
#include <ATMSIM_Utils.H>
#include <AtmSim_ProbCommon.H>

using namespace amrex;

enum class SoundingVapor { Dry, Moist };

void
fill_state_from_sounding (const Box &bx,
                                     Array4<Real> const &state,
                                     GeometryData const &geomdata,
                                     Array4<const Real> const &center_height_arr,
                                     Array4<const Real> const &z_node_arr,
                                     SoundingVapor humidity,
                                     InputProfileData const &sounding_data);
void
fill_state_hse_from_sounding (const Box &bx,
                                    Array4<Real> const &state,
                                    Array4<Real> const &hse_rho_view,
                                    Array4<Real> const &hse_pressure_arr,
                                    Array4<Real> const &hse_exner_arr,
                                    Array4<Real> const &hse_potential_arr,
                                    Array4<Real> const &hse_vapor_mix_arr,
                                    GeometryData const &geomdata,
                                    Array4<const Real> const &center_height_arr,
                                    Array4<const Real> const &z_node_arr,
                                    const Real& grav_accel,
                                    const Real& rd_cp_ratio,
                                    SoundingVapor humidity,
                                    InputProfileData const &sounding_data,
                                    const bool& sounding_is_isentropic,
                                    const int& ngz);

void
fill_velocities_from_sounding (const Box &bx,
                                     Array4<Real> const &vel_x_arr,
                                     Array4<Real> const &vel_y_arr,
                                     Array4<Real> const &vel_z_arr,
                                     GeometryData const &geomdata,
                                     Array4<const Real> const &z_node_arr,
                                     InputProfileData const &sounding_data);

const InputProfileData&
ATMSIM::snd_profile_lev (int lev)
{
    const bool has_sounding_data = !sounding_profile_data.z_inp_profile.empty() &&
                               !sounding_profile_data.z_inp_profile[0].empty();
    if (lev == 0 || !has_sounding_data) { return sounding_profile_data; }

    if (sounding_profile_data_fine.size() <= lev) { sounding_profile_data_fine.resize(lev+1); }
    if (!sounding_profile_data_fine[lev]) {
        auto snd = std::make_unique<InputProfileData>(sounding_profile_data);
        const bool moist_enabled = (solveConfig.moist_physics_kind != MoistureScheme::None);
        for (int n = 0; n < snd->n_profile_files; n++) {
            snd->load_from_file(geom[lev], level_heights_stag[lev], n, moist_enabled);
        }
        if (solveConfig.sounding_profile_type == ProfileKind::Parametric) {
            snd->integrate_density_pressure(0);
        } else if (solveConfig.sounding_profile_type == ProfileKind::ThetaUniform ||
                   solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform) {
            snd->exclude_vapor = (solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform);
            snd->integrate_density_pressure_isentropic(0);
        }
        sounding_profile_data_fine[lev] = std::move(snd);
    }
    return *sounding_profile_data_fine[lev];
}

const LsForceData&
ATMSIM::lsforce_at_level (int lev)
{
    if (lev == 0 || lsf.num_forcing_times <= 0) { return lsf; }

    if (lsforce_fine.size() <= lev) { lsforce_fine.resize(lev+1); }
    if (!lsforce_fine[lev]) {
        auto l = std::make_unique<LsForceData>(lsf);
        l->log_details = false;
        l->resample_forcing(geom[lev].data(), level_heights_stag[lev], snd_profile_lev(lev));
        lsforce_fine[lev] = std::move(l);
    }
    return *lsforce_fine[lev];
}

void
ATMSIM::load_state_from_sounding (int lev)
{
    if (lev == 0) {
        if (sounding_profile_data.input_profile_file.empty()) {
            Error("sounding_file file name must be provided via input");
        }

        sounding_profile_data.allocate_profile_arrays();

        bool moist_enabled = (solveConfig.moist_physics_kind != MoistureScheme::None);

        for (int n = 0; n < sounding_profile_data.n_profile_files; n++) {
            sounding_profile_data.load_from_file(geom[lev], level_heights_stag[lev], n, moist_enabled);
        }


        if (solveConfig.sounding_profile_type == ProfileKind::Parametric) {
            sounding_profile_data.integrate_density_pressure(0);
        } else if (solveConfig.sounding_profile_type == ProfileKind::ThetaUniform ||
                   solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform) {
            sounding_profile_data.exclude_vapor = (solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform);
            sounding_profile_data.integrate_density_pressure_isentropic(0);
        }

    } else {
        background_state[lev-1].FillBoundary(geom[lev-1].periodicity());
        InterpFromCoarseLevel(background_state[lev], background_state[lev].nGrowVect(),
                              IntVect(0,0,0),
                              background_state[lev-1], 0, 0, background_state[lev].nComp(),
                              geom[lev-1], geom[lev],
                              refRatio(lev-1), &cell_cons_interp,
                              domain_bc_records, ReferenceBoundaryIds::ref_density_bc_comp);

         (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());
    }

    const InputProfileData& snd_profile = snd_profile_lev(lev);

    auto& state_vec_new = vars_next[lev];

    const bool uses_constant_density = (solveConfig.sounding_profile_type == ProfileKind::HomogeneousDensity);

    MultiFab hydrostatic_density (background_state[lev], make_alias, ReferenceProfile::base_density_comp, 1);
    MultiFab th_hse_state(background_state[lev], make_alias, ReferenceProfile::base_theta_comp, 1);
    MultiFab vap_hse_base(background_state[lev], make_alias, ReferenceProfile::base_vapor_comp, 1);

    const bool moisture_present   = (solveConfig.moist_physics_kind != MoistureScheme::None);

    if (uses_constant_density) {
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(state_vec_new[Vars::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box &bx = mfi.tilebox();
            const auto &cell_state_arr = state_vec_new[Vars::cons].array(mfi);
            Array4<Real const> center_height_arr = (z_phys_center[lev]) ? z_phys_center[lev]->const_array(mfi) : Array4<Real const>{};
            Array4<Real const> z_node_arr = (z_phys_nd[lev]) ? z_phys_nd[lev]->const_array(mfi) : Array4<Real const>{};

            fill_state_from_sounding(bx, cell_state_arr, geom[lev].data(), center_height_arr, z_node_arr,
                                           moisture_present ? SoundingVapor::Moist : SoundingVapor::Dry,
                                           snd_profile);
        }
        refresh_hse_pressure_exner(background_state[lev], solveConfig.rdOverCp);
    } else {
        fill_reference_from_sounding(lev, background_state[lev]);

        MultiFab::Copy(state_vec_new[Vars::cons], hydrostatic_density, 0, ConsDensity_comp, 1, 1);

        MultiFab::Copy(state_vec_new[Vars::cons], th_hse_state, 0, RhoPotTemp_comp, 1, 1);
        MultiFab::Multiply(state_vec_new[Vars::cons], state_vec_new[Vars::cons], ConsDensity_comp, RhoPotTemp_comp, 1, 1);

        if (moisture_present) {
            MultiFab::Copy(state_vec_new[Vars::cons], vap_hse_base, 0, RhoMoist1_comp, 1, 1);
            MultiFab::Multiply(state_vec_new[Vars::cons], state_vec_new[Vars::cons], ConsDensity_comp, RhoMoist1_comp, 1, 1);
        }
    }

    for (MFIter mfi(state_vec_new[Vars::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box &bx = mfi.tilebox();
        const auto& wind_u_arr = state_vec_new[Vars::xvel].array(mfi);
        const auto& wind_v_arr = state_vec_new[Vars::yvel].array(mfi);
        const auto& vert_vel_arr = state_vec_new[Vars::zvel].array(mfi);
        const auto& z_node_arr = (z_phys_nd[lev]) ? z_phys_nd[lev]->const_array(mfi) : Array4<Real const>{};
        fill_velocities_from_sounding(bx, wind_u_arr, wind_v_arr, vert_vel_arr,
                                            geom[lev].data(), z_node_arr, snd_profile);
    }
}

void
ATMSIM::fill_reference_from_sounding (int lev, MultiFab& reference_state_mf)
{
    AMREX_ALWAYS_ASSERT(solveConfig.sounding_profile_type != ProfileKind::HomogeneousDensity);

    const IntVect ngb = reference_state_mf.nGrowVect();
    const int     ngz = ngb[2];
    MultiFab grid_ref_mf;
    std::unique_ptr<MultiFab> z_node_g_mf, z_cc_grown_mf;
    make_base_state_padded(lev, reference_state_mf, ngb[0], IntVect(0,0,ngz), grid_ref_mf, z_node_g_mf, z_cc_grown_mf);
    AMREX_ALWAYS_ASSERT(ngb[1] == ngb[0]);

    fill_reference_from_sounding_on(lev, grid_ref_mf, *z_node_g_mf, (z_phys_center[lev]) ? z_cc_grown_mf.get() : nullptr);

    transfer_base_state_from_grown(lev, reference_state_mf, grid_ref_mf);

    extend_hydrostatic_profile_vertical(lev, reference_state_mf);

    if (has_nest_base_state(lev)) {
        build_nested_reference_state(lev, reference_state_mf);
    }
}

void
ATMSIM::fill_reference_from_sounding_on (int lev, MultiFab& grid_ref_mf,
                                              const MultiFab& z_node_g_mf, const MultiFab* z_cc_grown_mf)
{
    const InputProfileData& snd_profile = snd_profile_lev(lev);

    const bool sounding_is_isentropic = (solveConfig.sounding_profile_type == ProfileKind::ThetaUniform ||
                               solveConfig.sounding_profile_type == ProfileKind::DryThetaUniform);

    const Real grav_accel = solveConfig.gravity;
    const Real rd_cp_ratio   = solveConfig.rdOverCp;
    const bool moisture_present   = (solveConfig.moist_physics_kind != MoistureScheme::None);

    const int ngz = grid_ref_mf.nGrowVect()[2];

    MultiFab cons_scratch(grid_ref_mf.boxArray(), grid_ref_mf.DistributionMap(), RhoMoist1_comp+1, 0);

    MultiFab hydrostatic_density (grid_ref_mf, make_alias, ReferenceProfile::base_density_comp, 1);
    MultiFab th_hse_state(grid_ref_mf, make_alias, ReferenceProfile::base_theta_comp, 1);
    MultiFab vap_hse_base(grid_ref_mf, make_alias, ReferenceProfile::base_vapor_comp, 1);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(grid_ref_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box &bx = mfi.tilebox();
        const auto& cell_state_arr = cons_scratch.array(mfi);
        const auto& base_state_arr   = grid_ref_mf.array(mfi);
        Array4<Real>  hse_rho_view(base_state_arr, ReferenceProfile::base_density_comp , 1);
        Array4<Real>  hse_pressure_arr(base_state_arr, ReferenceProfile::pbase_comp , 1);
        Array4<Real> hse_exner_arr(base_state_arr, ReferenceProfile::ref_exner_comp, 1);
        Array4<Real> hse_potential_arr(base_state_arr, ReferenceProfile::base_theta_comp, 1);
        Array4<Real> hse_vapor_mix_arr(base_state_arr, ReferenceProfile::base_vapor_comp, 1);

        Array4<Real const> center_height_arr = (z_cc_grown_mf) ? z_cc_grown_mf->const_array(mfi) : Array4<Real const>{};
        Array4<Real const> z_node_arr = z_node_g_mf.const_array(mfi);

        fill_state_hse_from_sounding(bx, cell_state_arr,
            hse_rho_view, hse_pressure_arr, hse_exner_arr, hse_potential_arr, hse_vapor_mix_arr,
            geom[lev].data(), center_height_arr, z_node_arr,
            grav_accel, rd_cp_ratio,
            moisture_present ? SoundingVapor::Moist : SoundingVapor::Dry, snd_profile,
            sounding_is_isentropic, ngz);
    }

    bool preserve_theta = true;
    adjust_columns_to_heights(hydrostatic_density, th_hse_state, vap_hse_base, vap_hse_base, &z_node_g_mf, geom[lev], preserve_theta);

    refresh_hse_pressure_exner(grid_ref_mf, rd_cp_ratio);
}

void
ATMSIM::refresh_ref_state_sounding (int lev, MultiFab& reference_state_mf)
{
    fill_reference_from_sounding(lev, reference_state_mf);
}

void
fill_state_from_sounding (const Box &bx,
                                Array4<Real> const &state,
                                GeometryData const &geomdata,
                                Array4<const Real> const &center_height_arr,
                                Array4<const Real> const &z_node_arr,
                                SoundingVapor humidity,
                                InputProfileData const &sounding_data)
{
    const Real* z_inp_profile     = sounding_data.z_inp_profile_d[0].dataPtr();
    const Real* sounding_potential_temp = sounding_data.theta_inp_profile_d[0].dataPtr();
    const Real* sounding_vapor_mix    = sounding_data.qv_inp_profile_d[0].dataPtr();
    const int   sounding_count  = sounding_data.size(0);

    const Real* prob_lo = geomdata.ProbLo();
    const Real* dx = geomdata.CellSize();
    const Real  lower_height = prob_lo[2];
    const Real  dz   = dx[2];

    const Box& gbx = bx;

    const bool theta_relative_to_terrain = sounding_data.theta_relative_to_terrain && static_cast<bool>(z_node_arr);
    const int  klo = geomdata.Domain().smallEnd(2);

    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        const Real z = (center_height_arr) ? center_height_arr(i,j,k) : lower_height + (k + half_value) * dz;
        const Real theta_z = (theta_relative_to_terrain)
                        ? z - fourth * (z_node_arr(i,j,klo) + z_node_arr(i+1,j,klo) + z_node_arr(i,j+1,klo) + z_node_arr(i+1,j+1,klo))
                        : z;

        Real ref_density = one;

        state(i, j, k, ConsDensity_comp) = ref_density;

        state(i, j, k, RhoPotTemp_comp) = ref_density * lerp_1d(z_inp_profile, sounding_potential_temp, theta_z, sounding_count);

        if (humidity == SoundingVapor::Moist) {
            state(i, j, k, RhoMoist1_comp) = ref_density * lerp_1d(z_inp_profile, sounding_vapor_mix, z, sounding_count);
        }
    });
}

void
fill_state_hse_from_sounding (const Box &bx,
                                    Array4<Real> const &state,
                                    Array4<Real> const &hse_rho_view,
                                    Array4<Real> const &hse_pressure_arr,
                                    Array4<Real> const &hse_exner_arr,
                                    Array4<Real> const &hse_potential_arr,
                                    Array4<Real> const &hse_vapor_mix_arr,
                                    GeometryData const &geomdata,
                                    Array4<const Real> const &center_height_arr,
                                    Array4<const Real> const &z_node_arr,
                                    const Real&  ,
                                    const Real& rd_cp_ratio,
                                    SoundingVapor humidity,
                                    InputProfileData const &sounding_data,
                                    const bool& sounding_is_isentropic,
                                    const int& ngz)
{
    const Real* z_inp_profile     = sounding_data.z_inp_profile_d[0].dataPtr();
    const Real* sounding_air_density   = sounding_data.rho_inp_profile_d.dataPtr();
    const Real* sounding_potential_temp = sounding_data.theta_inp_profile_d[0].dataPtr();
    const Real* sounding_vapor_mix    = sounding_data.qv_inp_profile_d[0].dataPtr();
    const int   sounding_count  = sounding_data.size(0);
    const bool anelastic_assume_dry  = sounding_data.exclude_vapor;

    const Real* prob_lo = geomdata.ProbLo();
    const Real* dx = geomdata.CellSize();
    const Real  lower_height = prob_lo[2];
    const Real  dz   = dx[2];

    int bottom_k = geomdata.Domain().smallEnd(2);
    int top_idx = geomdata.Domain().bigEnd(2);

    const Box& gbx = bx;

    const bool theta_relative_to_terrain = sounding_data.theta_relative_to_terrain && static_cast<bool>(z_node_arr);

    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        const Real z = (center_height_arr) ? center_height_arr(i,j,k)
                                  : lower_height + (k + half_value) * dz;

        Real air_density_k   = lerp_1d(z_inp_profile, sounding_air_density, z, sounding_count);
        Real weighted_theta = air_density_k * lerp_1d(z_inp_profile, sounding_potential_temp, z, sounding_count);
        if (theta_relative_to_terrain) {
            const Real z_ground_mf = fourth * (z_node_arr(i,j,bottom_k) + z_node_arr(i+1,j,bottom_k) + z_node_arr(i,j+1,bottom_k) + z_node_arr(i+1,j+1,bottom_k));
            air_density_k = weighted_theta / lerp_1d(z_inp_profile, sounding_potential_temp, z - z_ground_mf, sounding_count);
        }

        Real base_air_density = air_density_k;
        if (sounding_is_isentropic) {
            base_air_density = weighted_theta / sounding_potential_temp[0];
        }

        state(i, j, k, ConsDensity_comp) = air_density_k;

        state(i, j, k, RhoPotTemp_comp) = weighted_theta;

        Real vap_sounding_k = zero;
        if (humidity == SoundingVapor::Moist) {
            vap_sounding_k = lerp_1d(z_inp_profile, sounding_vapor_mix, z, sounding_count);
            state(i, j, k, RhoMoist1_comp) = air_density_k * vap_sounding_k;
        }

        if (anelastic_assume_dry) vap_sounding_k = 0;
        hse_rho_view (i,j,k) = base_air_density;
        hse_pressure_arr (i,j,k) = getPressureFromRhoTheta(weighted_theta, vap_sounding_k);
        hse_exner_arr(i,j,k) = getExnerFromRhoTheta(weighted_theta, rd_cp_ratio, vap_sounding_k);
        hse_potential_arr(i,j,k) = getRhoThetaFromPressure(hse_pressure_arr(i,j,k), vap_sounding_k) / base_air_density;
        hse_vapor_mix_arr(i,j,k) = vap_sounding_k;

        if (sounding_is_isentropic) {
            AMREX_ALWAYS_ASSERT(std::abs(hse_potential_arr(i,j,k) - sounding_potential_temp[0]) < 1e-12);
        }

        if (k==bottom_k)
        {
            for (int kk = 1; kk <= ngz; kk++) {
                 hse_rho_view(i, j, k-kk) =  hse_rho_view(i,j,k);
                 hse_pressure_arr(i, j, k-kk) =  hse_pressure_arr(i,j,k);
                hse_exner_arr(i, j, k-kk) = hse_exner_arr(i,j,k);
                hse_potential_arr(i, j, k-kk) = hse_potential_arr(i,j,k);
                hse_vapor_mix_arr(i, j, k-kk) = hse_vapor_mix_arr(i,j,k);
            }
        }
        else if (k==top_idx)
        {
            for (int kk = 1; kk <= ngz; kk++) {
                 hse_rho_view(i, j, k+kk) =  hse_rho_view(i,j,k);
                 hse_pressure_arr(i, j, k+kk) =  hse_pressure_arr(i,j,k);
                hse_exner_arr(i, j, k+kk) = hse_exner_arr(i,j,k);
                hse_potential_arr(i, j, k+kk) = hse_potential_arr(i,j,k);
                hse_vapor_mix_arr(i, j, k+kk) = hse_vapor_mix_arr(i,j,k);
            }
        }
    });
}

void
fill_velocities_from_sounding (const Box &bx,
                                     Array4<Real> const &vel_x_arr,
                                     Array4<Real> const &vel_y_arr,
                                     Array4<Real> const &vel_z_arr,
                                     GeometryData const &geomdata,
                                     Array4<const Real> const &z_node_arr,
                                     InputProfileData const &sounding_data)
{
    const Real* z_inp_profile     = sounding_data.z_inp_profile_d[0].dataPtr();
    const Real* sounding_vel_x     = sounding_data.U_inp_profile_d[0].dataPtr();
    const Real* sounding_vel_y     = sounding_data.V_inp_profile_d[0].dataPtr();
    const int   sounding_count  = sounding_data.size(0);

    const Real* prob_lo = geomdata.ProbLo();
    const Real* dx = geomdata.CellSize();
    const Real  lower_height = prob_lo[2];
    const Real  dz   = dx[2];

    const Box& gbx = bx;

    const Box& xbx = surroundingNodes(gbx,0);
    const Box& ybx = surroundingNodes(gbx,1);
    const Box& zbx = surroundingNodes(gbx,2);

    const bool wind_follows_terrain = sounding_data.wind_relative_to_terrain && static_cast<bool>(z_node_arr);
    const int  klo = geomdata.Domain().smallEnd(2);

    ParallelFor(xbx, ybx, zbx,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real z = (z_node_arr) ? fourth*( z_node_arr(i,j  ,k  )
                                   + z_node_arr(i,j+1,k  )
                                   + z_node_arr(i,j  ,k+1)
                                   + z_node_arr(i,j+1,k+1))
                            : lower_height + (k + half_value) * dz;
        if (wind_follows_terrain) { z -= half_value * (z_node_arr(i,j,klo) + z_node_arr(i,j+1,klo)); }

        vel_x_arr(i, j, k) = lerp_1d(z_inp_profile, sounding_vel_x, z, sounding_count);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        Real z = (z_node_arr) ? fourth*( z_node_arr(i  ,j,k  )
                                   + z_node_arr(i+1,j,k  )
                                   + z_node_arr(i  ,j,k+1)
                                   + z_node_arr(i+1,j,k+1))
                            : lower_height + (k + half_value) * dz;
        if (wind_follows_terrain) { z -= half_value * (z_node_arr(i,j,klo) + z_node_arr(i+1,j,klo)); }

        vel_y_arr(i, j, k) = lerp_1d(z_inp_profile, sounding_vel_y, z, sounding_count);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        vel_z_arr(i, j, k) = zero;
    });
}
