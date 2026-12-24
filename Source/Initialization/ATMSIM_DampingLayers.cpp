#include <ATMSIM.H>
#include <AtmSim_ParFunctions.H>
#include <AtmSim_Interpolation_1D.H>

using namespace amrex;

void
ATMSIM::setupRayleigh_at_level (const int& lev)
{
    const int khi = geom[0].Domain().bigEnd(2);
    solveConfig.dampingSettings.damp_top_height = (solveConfig.terrain_mode == TerrainKind::None) ?  geom[0].ProbHi(2) : level_heights_stag[0][khi+1];

    host_damping_ptrs[lev].resize(RelaxComp::nvars);
    d_rayleigh_profiles[lev].resize(RelaxComp::nvars);

    const int rayleigh_z_cells = geom[lev].Domain().length(2);

    for (int n = 0; n < RelaxComp::nvars; n++) {
        host_damping_ptrs[lev][n].resize(rayleigh_z_cells, 0.0_rt);
        d_rayleigh_profiles[lev][n].resize(rayleigh_z_cells, 0.0_rt);
    }

    host_taper_ptrs[lev].resize(rayleigh_z_cells);
    d_sinesq_profiles[lev].resize(rayleigh_z_cells);

    host_taper_stag_ptrs[lev].resize(rayleigh_z_cells+1);
    d_sinesq_staggered_profiles[lev].resize(rayleigh_z_cells+1);

    Real ztop_val     = solveConfig.dampingSettings.damp_top_height;
    Real zdamp_len    = solveConfig.dampingSettings.rayleigh_zlen;

    for (int k = 0; k < rayleigh_z_cells; k++) {
        Real z = half_value * (level_heights_stag[lev][k] + level_heights_stag[lev][k+1]);
        if (z > (ztop_val - zdamp_len)) {
            Real damp_frac = one - (ztop_val - z) / zdamp_len;
            Real s = std::sin(PiHalf*damp_frac);
            host_taper_ptrs[lev][k] = s*s;
        } else {
            host_taper_ptrs[lev][k] = zero;
        }
    }

    for (int k = 0; k < rayleigh_z_cells+1; k++) {
        Real z = level_heights_stag[lev][k];
        if (z > (ztop_val - zdamp_len)) {
            Real damp_frac = one - (ztop_val - z) / zdamp_len;
            Real s = std::sin(PiHalf*damp_frac);
            host_taper_stag_ptrs[lev][k] = s*s;
        } else {
            host_taper_stag_ptrs[lev][k] = zero;
        }
    }

    prob->atmsim_init_rayleigh_damping(host_damping_ptrs[lev], geom[lev], z_phys_nd[lev],
                            solveConfig.dampingSettings.rayleigh_zlen);

    if (solveConfig.startup_mode == InitialSource::Sounding_File) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!sounding_profile_data.z_inp_profile.empty() &&
                                         !sounding_profile_data.z_inp_profile[0].empty(),
            "setupRayleigh_at_level: the input snd_profile must be loaded before the RelaxComp "
            "reference profiles are set");
        setRayleighRefSoundingLev(lev);
    }

    for (int n = 0; n < RelaxComp::nvars; n++) {
        Gpu::copy(Gpu::hostToDevice, host_damping_ptrs[lev][n].begin(), host_damping_ptrs[lev][n].end(),
                  d_rayleigh_profiles[lev][n].begin());
    }
    Gpu::copy(Gpu::hostToDevice, host_taper_ptrs[lev].begin(), host_taper_ptrs[lev].end(), d_sinesq_profiles[lev].begin());
    Gpu::copy(Gpu::hostToDevice, host_taper_stag_ptrs[lev].begin(), host_taper_stag_ptrs[lev].end(), d_sinesq_staggered_profiles[lev].begin());
}

void
ATMSIM::setRayleighRefSoundingLev (int lev)
{
    const InputProfileData& snd = snd_profile_lev(lev);
    const Real* z_inp_profile     = snd.z_inp_profile[0].dataPtr();
    const Real* sounding_vel_x     = snd.sounding_vel_x[0].dataPtr();
    const Real* sounding_vel_y     = snd.sounding_vel_y[0].dataPtr();
    const Real* sounding_potential_temp = snd.sounding_potential_temp[0].dataPtr();
    const int   sounding_count  = snd.size(0);

    const int Nz = geom[lev].Domain().length(2);
    for (int k = 0; k < Nz; k++)
    {
        const Real zcc = half_value * (level_heights_stag[lev][k] + level_heights_stag[lev][k+1]);
        host_damping_ptrs[lev][RelaxComp::xvel_base][k]     = lerp_1d(z_inp_profile, sounding_vel_x, zcc, sounding_count);
        host_damping_ptrs[lev][RelaxComp::yvel_base][k]     = lerp_1d(z_inp_profile, sounding_vel_y, zcc, sounding_count);
        host_damping_ptrs[lev][RelaxComp::w_bar_prof][k]     = zero;
        host_damping_ptrs[lev][RelaxComp::theta_bar_rayl][k] = lerp_1d(z_inp_profile, sounding_potential_temp, zcc, sounding_count);
    }
}

void
ATMSIM::sponge_file (int lev)
{
    if (lev == 0) {
        if (sponge_profile_data.input_relax_file.empty())
            Error("sounding_file file name must be provided via input");

        sponge_profile_data.load_from_file(geom[lev], level_heights_stag[lev]);
    }
}

void
ATMSIM::setupSpongeLayer ()
{
    host_absorber_ptrs.resize(max_level+1);
    d_sponge_profiles.resize(max_level+1);

    for (int lev = 0; lev <= finest_level; lev++) {
        setupSpongeLayer_at_level(lev);
    }
}

void
ATMSIM::setupSpongeLayer_at_level (int lev)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(host_absorber_ptrs.size()) > lev,
        "setupSpongeLayer_at_level: setupSpongeLayer must size the absorb_zone vectors first");

    host_absorber_ptrs[lev].resize(Absorb_zone::sponge_field_count);
    d_sponge_profiles[lev].resize(Absorb_zone::sponge_field_count);

    const int sponge_z_cells = geom[lev].Domain().length(2);

    for (int n = 0; n < Absorb_zone::sponge_field_count; n++) {
        host_absorber_ptrs[lev][n].resize(sponge_z_cells, 0.0_rt);
        d_sponge_profiles[lev][n].resize(sponge_z_cells, 0.0_rt);
    }
}

void
ATMSIM::setSpongeRefSounding (bool restarting)
{
    if (restarting) {
        sponge_profile_data.load_from_file(geom[0], level_heights_stag[0]);
    }

    for (int lev = 0; lev <= finest_level; lev++) {
        setSpongeRefLev(lev);
    }
}

void
ATMSIM::setSpongeRefLev (int lev)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sponge_profile_data.size() > 0,
        "setSpongeRefLev: the input absorb_zone file must be read before the absorb_zone "
        "profiles are set");

    const Real* z_inp_relax     = sponge_profile_data.z_inp_relax.dataPtr();
    const Real* sponge_ref_vel_x     = sponge_profile_data.sponge_ref_vel_x.dataPtr();
    const Real* sponge_ref_vel_y     = sponge_profile_data.sponge_ref_vel_y.dataPtr();
    const int   sponge_ref_count  = sponge_profile_data.size();

    const int khi = geom[lev].Domain().bigEnd()[2];
    Vector<Real> zcc(khi+1);

    if (z_phys_center[lev]) {
        reduce_to_level_max(zcc, z_phys_center[lev], level_heights_stag[lev]);
    } else {
        const auto *const prob_lo = geom[lev].ProbLo();
        const auto *const dx = geom[lev].CellSize();
        for (int k = 0; k <= khi; k++)
        {
            zcc[k] = prob_lo[2] + (k+half_value) * dx[2];
        }
    }

    for (int k = 0; k <= khi; k++)
    {
        host_absorber_ptrs[lev][Absorb_zone::mean_u_sponge][k] = lerp_1d(z_inp_relax, sponge_ref_vel_x, zcc[k], sponge_ref_count);
        host_absorber_ptrs[lev][Absorb_zone::mean_v_sponge][k] = lerp_1d(z_inp_relax, sponge_ref_vel_y, zcc[k], sponge_ref_count);
    }

    Gpu::copy(Gpu::hostToDevice, host_absorber_ptrs[lev][Absorb_zone::mean_u_sponge].begin(), host_absorber_ptrs[lev][Absorb_zone::mean_u_sponge].end(),
                     d_sponge_profiles[lev][Absorb_zone::mean_u_sponge].begin());
    Gpu::copy(Gpu::hostToDevice, host_absorber_ptrs[lev][Absorb_zone::mean_v_sponge].begin(), host_absorber_ptrs[lev][Absorb_zone::mean_v_sponge].end(),
                     d_sponge_profiles[lev][Absorb_zone::mean_v_sponge].begin());
}
