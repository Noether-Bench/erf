#include "ATMSIM_SingleMoment6.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_Constants.H"

#include <AMReX_Gpu.H>
#include "ATMSIM_STATE_LAW.H"

using namespace amrex;

void
SNGLMOM6::Init (const MultiFab& state_working,
            const BoxArray&,
            const Geometry& geom,
            const Real& advance_timestep,
            std::unique_ptr<MultiFab>& z_phys_nd,
            std::unique_ptr<MultiFab>& jacobian_cc)
{
    dt = advance_timestep;
    m_geom = geom;

    m_height_nodes = z_phys_nd.get();
    m_jac_det_cc = jacobian_cc.get();

    m_column_layout.define(state_working.boxArray(), geom.Domain());

    MicFieldMap.resize(m_moist_field_count);
    MicFieldMap = {MicIndex_SingleMoment6::rain_precip_sum, MicIndex_SingleMoment6::snow_precip_sum,
                 MicIndex_SingleMoment6::graupel_precip_sum, MicIndex_SingleMoment6::total_precip_sum};

    Arena* Chosen_Arena = The_Arena();

    for (int ivar = 0; ivar < MicIndex_SingleMoment6::VarCount; ++ivar) {
        mic_field_ptrs[ivar] = std::make_shared<MultiFab>(state_working.boxArray(), state_working.DistributionMap(),
                                                        1, state_working.nGrowVect(),
                                                        MFInfo().SetArena(Chosen_Arena));
        mic_field_ptrs[ivar]->setVal(0.0);
    }

    m_settling_flux.define(state_working.boxArray(), state_working.DistributionMap(),
                 {RhoMoist3_comp, RhoMoist4_comp, RhoMoist5_comp, RhoMoist6_comp});

    nlev = m_geom.Domain().length(2);
    zlo = m_geom.Domain().smallEnd(2);
    zhi = m_geom.Domain().bigEnd(2);

    precompute_scheme_coeffs();
}

void
SNGLMOM6::Import_State_to_Micro (const MultiFab& state_working)
{
    Import_State_to_Micro(state_working, nullptr);
}

void
SNGLMOM6::Import_State_to_Micro (const MultiFab& state_working,
                           const MultiFab* background_state)
{
    check_base_state_present(background_state);
    const bool anelastic_p0_flag =
        m_anelastic_pressure_mode;

    for (MFIter mfi(state_working); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.growntilebox();
        auto states = state_working.array(mfi);

        auto rho = mic_field_ptrs[MicIndex_SingleMoment6::rho]->array(mfi);
        auto pottemp = mic_field_ptrs[MicIndex_SingleMoment6::pottemp]->array(mfi);
        auto tabs = mic_field_ptrs[MicIndex_SingleMoment6::tabs]->array(mfi);
        auto pres = mic_field_ptrs[MicIndex_SingleMoment6::pres]->array(mfi);
        const auto ref_state_array = background_state ? background_state->const_array(mfi) : Array4<Real const>{};
        auto qv = mic_field_ptrs[MicIndex_SingleMoment6::qv]->array(mfi);
        auto qc = mic_field_ptrs[MicIndex_SingleMoment6::qc]->array(mfi);
        auto qi = mic_field_ptrs[MicIndex_SingleMoment6::qi]->array(mfi);
        auto qr = mic_field_ptrs[MicIndex_SingleMoment6::qr]->array(mfi);
        auto qs = mic_field_ptrs[MicIndex_SingleMoment6::qs]->array(mfi);
        auto qg = mic_field_ptrs[MicIndex_SingleMoment6::qg]->array(mfi);
        const Real rdOverCp = m_rdOverCp;

        ParallelFor(bx_tile, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            single_moment6_copy_state_to_micro_cell(
                states, ref_state_array, rho, pottemp, tabs, pres, qv, qc, qi, qr,
                qs, qg, rdOverCp, anelastic_p0_flag, i, j, k);
        });
    }
}

void
SNGLMOM6::Refresh_Micro_Vars (MultiFab& state_working,
                         const MultiFab* background_state)
{
    Import_State_to_Micro(state_working, background_state);
}

void
SNGLMOM6::precompute_scheme_coeffs ()
{
    using amrex::Real;

    auto gamma_fn = [](Real x) -> Real {
        if (x == Real(1.0)) return Real(0.0);
        constexpr Real euler = Real(0.577215664901532);
        Real result = x * std::exp(euler * x);
        for (int i = 1; i <= 10000; ++i) {
            Real y = Real(i);
            result = result * (Real(1.0) + x/y) * std::exp(-x/y);
        }
        return Real(1.0) / result;
    };

    const Real surface_density     = Real(1.28);
    const Real liq_water_dens     = Real(bulk_dens_water);
    const Real snow_density_local = snow_bulk_density;
    const Real cl       = Real(liquid_spheat);
    const Real cp_vapor_local  = Real(vapor_spheat);

    if (m_hail_mode) {
        m_intercept_g       = Real(4.0e4);
        m_graup_dens      = Real(700.0);
        m_vcoefg      = Real(285.0);
        m_vexpg      = Real(0.8);
        m_slope_gmax = Real(2.0e4);
    } else {
        m_intercept_g       = Real(4.0e6);
        m_graup_dens      = Real(500.0);
        m_vcoefg      = Real(330.0);
        m_vexpg      = Real(0.8);
        m_slope_gmax = Real(6.0e4);
    }

    m_pi_const = Real(4.0) * std::atan(Real(1.0));
    m_latent_slope    = cl - cp_vapor_local;

    m_qc_ref  = Real(4.0)/Real(3.0) * m_pi_const * liq_water_dens
              * std::pow(r0, Real(3.0)) * num_conc_ref / surface_density;
    m_autoconv_coef = Real(0.104) * Real(9.8) * autoconv_eff
              / std::pow(num_conc_ref * liq_water_dens, Real(1.0)/Real(3.0))
              / air_visc * std::pow(surface_density, Real(4.0)/Real(3.0));
    m_cloud_drop_coef = m_pi_const * liq_water_dens / Real(6.0);

    m_vexpr1   = Real(1.0) + vexpr;
    m_vexpr2   = Real(2.5) + Real(0.5) * vexpr;
    m_vexpr3   = Real(3.0) + vexpr;
    m_vexpr4   = Real(4.0) + vexpr;
    m_vexpr6   = Real(6.0) + vexpr;
    m_gamma1r   = gamma_fn(m_vexpr1);
    m_gamma3r   = gamma_fn(m_vexpr3);
    m_rain_gamma4   = gamma_fn(m_vexpr4);
    m_gamma6r   = gamma_fn(m_vexpr6);
    m_gamma5ro2 = gamma_fn(m_vexpr2);
    m_fallvel_r    = vcoefr * m_rain_gamma4 / Real(6.0);
    m_colleff_r   = Real(1.0);
    m_accr_coef_r   = m_pi_const * n0r * vcoefr * m_gamma3r * Real(0.25) * m_colleff_r;
    m_pcoefr1  = Real(2.0) * m_pi_const * n0r * Real(0.78);
    m_pcoefr2  = Real(2.0) * m_pi_const * n0r * Real(0.31)
                * std::pow(vcoefr, Real(0.5)) * m_gamma5ro2;
    m_ice_mass_max = Real(2.08e22) * std::pow(ice_diam_max, Real(8.0));

    m_vexps1   = Real(1.0) + vexps;
    m_vexps2   = Real(2.5) + Real(0.5) * vexps;
    m_vexps3   = Real(3.0) + vexps;
    m_vexps4   = Real(4.0) + vexps;
    m_gamma1s   = gamma_fn(m_vexps1);
    m_gamma3s   = gamma_fn(m_vexps3);
    m_gamma4s   = gamma_fn(m_vexps4);
    m_gamma5so2 = gamma_fn(m_vexps2);
    m_fallvel_s    = vcoefs * m_gamma4s / Real(6.0);
    m_accr_coef_s   = m_pi_const * n0s * vcoefs * m_gamma3s * Real(0.25);
    m_pcoefs1  = Real(4.0) * n0s * Real(0.65);
    m_pcoefs2  = Real(4.0) * n0s * Real(0.44)
                * std::pow(vcoefs, Real(0.5)) * m_gamma5so2;
    m_pi_dens_n0r  = m_pi_const * liq_water_dens * n0r;
    m_pi_dens_n0s  = m_pi_const * snow_density_local * n0s;
    m_accretion_coef_c   = m_pi_const * n0s * vcoefs * m_gamma3s * Real(0.25) * colleff_c;

    m_vexpg1   = Real(1.0) + m_vexpg;
    m_vexpg2   = Real(2.5) + Real(0.5) * m_vexpg;
    m_vexpg3   = Real(3.0) + m_vexpg;
    m_vexpg4   = Real(4.0) + m_vexpg;
    m_gamma1g   = gamma_fn(m_vexpg1);
    m_gamma3g   = gamma_fn(m_vexpg3);
    m_gamma4g   = gamma_fn(m_vexpg4);
    m_accretion_coef_g   = m_pi_const * m_intercept_g * m_vcoefg * m_gamma3g * Real(0.25);
    m_gamma5go2 = gamma_fn(m_vexpg2);
    m_fallvel_g    = m_vcoefg * m_gamma4g / Real(6.0);
    m_pcoefg1  = Real(2.0) * m_pi_const * m_intercept_g * Real(0.78);
    m_pcoefg2  = Real(2.0) * m_pi_const * m_intercept_g * Real(0.31)
                * std::pow(m_vcoefg, Real(0.5)) * m_gamma5go2;
    m_graupel_intercept_coef  = m_pi_const * m_graup_dens * m_intercept_g;

    m_invslopermax  = Real(1.0) / slope_rmax;
    m_invslopesmax  = Real(1.0) / slope_smax;
    m_invslopegmax  = Real(1.0) / m_slope_gmax;
    m_invsloperbmax = std::pow(m_invslopermax, vexpr);
    m_invslopesbmax = std::pow(m_invslopesmax, vexps);
    m_invslopegbmax = std::pow(m_invslopegmax, m_vexpg);
    m_invsloper2max = m_invslopermax * m_invslopermax;
    m_invslopes2max = m_invslopesmax * m_invslopesmax;
    m_invslopeg2max = m_invslopegmax * m_invslopegmax;
    m_invsloper3max = m_invsloper2max * m_invslopermax;
    m_invslopes3max = m_invslopes2max * m_invslopesmax;
    m_invslopeg3max = m_invslopeg2max * m_invslopegmax;
}
