#include <AMReX_GpuContainers.H>
#include "ATMSIM_MicroModel.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_PlaneAverage.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_HorizontalTiles.H"

using namespace amrex;

namespace {

amrex::Real gather_host_value (const amrex::TableData<amrex::Real, 1>& src,
                                      const int lo,
                                      const int hi,
                                      const int k)
{
    amrex::TableData<amrex::Real, 1> host({lo}, {hi}, amrex::The_Pinned_Arena());
    host.copy(src);
    amrex::Gpu::streamSynchronize();
    return host.const_table()(k);
}

}

SAM::~SAM () = default;

void
SAM::Define (SolverSettings& sc)
{
    m_moisture_scheme = sc.moist_physics_kind;
    m_cond_factor = latent_cond / sc.c_p;
    m_fusion_coef  = latent_fusion / sc.c_p;
    m_sublim_coef  = latent_sublim / sc.c_p;
    m_avg_plane     = sc.average_plane_axis;
    m_rdOverCp    = sc.rdOverCp;
    m_allow_cond  = (!sc.pbl_blocks_condensation(m_level));
    set_anelastic_p0_mode(sc);
}

void
SAM::Init (const MultiFab& state_working,
           const BoxArray&  ,
           const Geometry& geom,
           const Real& advance_timestep,
           std::unique_ptr<MultiFab>& z_phys_nd,
           std::unique_ptr<MultiFab>& jacobian_cc)
{
    dt = advance_timestep;
    m_geom = geom;

    m_height_nodes = z_phys_nd.get();
    m_jac_det_cc   = jacobian_cc.get();

    MicFieldMap.resize(m_moist_field_count);
    MicFieldMap = {MicSlot::rain_precip_sum, MicSlot::snow_precip_sum, MicSlot::graupel_precip_sum, MicSlot::total_precip_sum};

    for (auto ivar = 0; ivar < MicSlot::VarCount; ++ivar) {
        mic_field_ptrs[ivar] = std::make_shared<MultiFab>(state_working.boxArray(), state_working.DistributionMap(),
                                                        1, state_working.nGrowVect());
        mic_field_ptrs[ivar]->setVal(0.);
    }

    m_settling_flux.define(state_working.boxArray(), state_working.DistributionMap(),
                 {RhoMoist4_comp, RhoMoist5_comp, RhoMoist6_comp, RhoMoist3_comp});

    nlev = m_geom.Domain().length(2);
    zlo  = m_geom.Domain().smallEnd(2);
    zhi  = m_geom.Domain().bigEnd(2);

    kernel_cr.resize({zlo},  {zhi});
    kernel_is.resize({zlo},  {zhi});
    kernel_cs.resize({zlo},  {zhi});
    ice_scale.resize({zlo}, {zhi});
    vent_s_sqrt.resize({zlo},  {zhi});
    vent_s_pow.resize({zlo},  {zhi});
    kernel_ig.resize({zlo},  {zhi});
    kernel_cg.resize({zlo},  {zhi});
    vent_g_sqrt.resize({zlo},  {zhi});
    vent_g_pow.resize({zlo},  {zhi});
    vent_r_sqrt.resize({zlo},  {zhi});
    vent_r_pow.resize({zlo},  {zhi});

    column_density.resize({zlo}, {zhi});
    column_pressure.resize({zlo}, {zhi});
    column_temp.resize({zlo}, {zhi});
}


void
SAM::Import_State_to_Micro (const MultiFab& state_working)
{
    Import_State_to_Micro(state_working, nullptr);
}

void
SAM::Import_State_to_Micro (const MultiFab& state_working,
                          const MultiFab* background_state)
{
    check_base_state_present(background_state);
    const bool anelastic_p0_flag =
        m_anelastic_pressure_mode;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto& bx_tile = mfi.growntilebox();

        auto states_view = state_working.array(mfi);

        auto vapor_array    = mic_field_ptrs[MicSlot::qv]->array(mfi);
        auto cloud_liq_array    = mic_field_ptrs[MicSlot::qcl]->array(mfi);
        auto ice_mixratio_array    = mic_field_ptrs[MicSlot::qci]->array(mfi);
        auto cloud_condensate_array    = mic_field_ptrs[MicSlot::qn]->array(mfi);
        auto total_water_array    = mic_field_ptrs[MicSlot::qt]->array(mfi);

        auto rain_precip_array   = mic_field_ptrs[MicSlot::qpr]->array(mfi);
        auto snow_precip_array   = mic_field_ptrs[MicSlot::qps]->array(mfi);
        auto graupel_precip_array   = mic_field_ptrs[MicSlot::qpg]->array(mfi);
        auto qprec_array    = mic_field_ptrs[MicSlot::qp]->array(mfi);

        auto density_array   = mic_field_ptrs[MicSlot::rho]->array(mfi);
        auto pot_temp_array = mic_field_ptrs[MicSlot::pottemp]->array(mfi);
        auto abs_temp_array  = mic_field_ptrs[MicSlot::tabs]->array(mfi);
        auto ref_pressure_view  = mic_field_ptrs[MicSlot::pres]->array(mfi);
        const auto ref_state_array = background_state ? background_state->const_array(mfi) : Array4<Real const>{};
        const Real rdOverCp = m_rdOverCp;

        ParallelFor(bx_tile, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            sam_gather_micro_cell(
                states_view, ref_state_array, density_array, pot_temp_array, vapor_array,
                cloud_liq_array, ice_mixratio_array, cloud_condensate_array, total_water_array, rain_precip_array, snow_precip_array,
                graupel_precip_array, qprec_array, abs_temp_array, ref_pressure_view, rdOverCp,
                anelastic_p0_flag, i, j, k);
        });
    }
}

void
SAM::Refresh_Micro_Vars (MultiFab& state_working,
                        const MultiFab* background_state)
{
    Import_State_to_Micro(state_working, background_state);
    Fill_Rate_Tables(m_anelastic_pressure_mode);
}

void SAM::Fill_Rate_Tables (const bool anelastic_p0_flag)
{
    auto rain_cloud_acc_t  = kernel_cr.table();
    auto snow_ice_acc_t  = kernel_is.table();
    auto snow_cloud_acc_t  = kernel_cs.table();
    auto ice_factor_t = ice_scale.table();
    auto snow_evap1_t  = vent_s_sqrt.table();
    auto snow_evap2_t  = vent_s_pow.table();
    auto grau_ice_acc_t  = kernel_ig.table();
    auto grau_cloud_acc_t  = kernel_cg.table();
    auto grau_evap1_t  = vent_g_sqrt.table();
    auto grau_evap2_t  = vent_g_pow.table();
    auto rain_evap1_t  = vent_r_sqrt.table();
    auto rain_evap2_t  = vent_r_pow.table();

    auto column_density_t  = column_density.table();
    auto column_pressure_t = column_pressure.table();
    auto column_temp_t = column_temp.table();

    Real gamma_3  = atmsim_gamma_fn(three             );
    Real gamma_rain1 = atmsim_gamma_fn(three+vel_exp_rain      );
    Real gamma_rain2 = atmsim_gamma_fn((Real(5.0)+vel_exp_rain)/two);
    Real gamma_snow1 = atmsim_gamma_fn(three+vel_exp_snow      );
    Real gamma_snow2 = atmsim_gamma_fn((Real(5.0)+vel_exp_snow)/two);
    Real gamma_grau1 = atmsim_gamma_fn(three+vel_exp_graupel      );
    Real gamma_grau2 = atmsim_gamma_fn((Real(5.0)+vel_exp_graupel)/two);

    PlaneMeanReducer density_mean(mic_field_ptrs[MicSlot::rho].get(), m_geom, m_avg_plane);
    PlaneMeanReducer theta_lvl_avg(mic_field_ptrs[MicSlot::pottemp].get(), m_geom, m_avg_plane);
    PlaneMeanReducer vap_plane_avg(mic_field_ptrs[MicSlot::qv].get(), m_geom, m_avg_plane);
    PlaneMeanReducer pressure_mean(mic_field_ptrs[MicSlot::pres].get(), m_geom, m_avg_plane);
    PlaneMeanReducer tabs_plane_avg(mic_field_ptrs[MicSlot::tabs].get(), m_geom, m_avg_plane);
    density_mean.do_plane_averages(AxisZ(), density_mean.field());
    if (anelastic_p0_flag) {
        pressure_mean.do_plane_averages(AxisZ(), pressure_mean.field());
        tabs_plane_avg.do_plane_averages(AxisZ(), tabs_plane_avg.field());
    } else {
        theta_lvl_avg.do_plane_averages(AxisZ(), theta_lvl_avg.field());
        vap_plane_avg.do_plane_averages(AxisZ(), vap_plane_avg.field());
    }

    int ncell = density_mean.profile_cell_count();

    Gpu::HostVector<Real> rho_center(ncell), theta_vec_h(ncell), vap_profile_h(ncell);
    Gpu::HostVector<Real> pressure_host(ncell), temp_host(ncell);
    density_mean.mean_profile(0, rho_center);
    if (anelastic_p0_flag) {
        pressure_mean.mean_profile(0, pressure_host);
        tabs_plane_avg.mean_profile(0, temp_host);
    } else {
        theta_lvl_avg.mean_profile(0, theta_vec_h);
        vap_plane_avg.mean_profile(0, vap_profile_h);
    }

    Gpu::DeviceVector<Real> density_list_d(ncell), pot_temp_prof_d(ncell), vapor_device(ncell);
    Gpu::DeviceVector<Real> pressure_device(ncell), temp_device(ncell);
    Gpu::copyAsync(Gpu::hostToDevice, rho_center.begin(), rho_center.end(), density_list_d.begin());
    if (anelastic_p0_flag) {
        Gpu::copyAsync(Gpu::hostToDevice, pressure_host.begin(), pressure_host.end(), pressure_device.begin());
        Gpu::copyAsync(Gpu::hostToDevice, temp_host.begin(), temp_host.end(), temp_device.begin());
    } else {
        Gpu::copyAsync(Gpu::hostToDevice, theta_vec_h.begin(), theta_vec_h.end(), pot_temp_prof_d.begin());
        Gpu::copyAsync(Gpu::hostToDevice, vap_profile_h.begin(), vap_profile_h.end(), vapor_device.begin());
    }
    Gpu::streamSynchronize();

    Real* density_devptr   = density_list_d.data();
    Real* theta_devptr = pot_temp_prof_d.data();
    Real* vapor_devptr    = vapor_device.data();
    Real* pressure_devptr  = pressure_device.data();
    Real* temp_devptr  = temp_device.data();

    ParallelFor(nlev, [=] AMREX_GPU_DEVICE (int k) noexcept
    {
        column_density_t(k)    = density_devptr[k];
        if (anelastic_p0_flag) {
            column_pressure_t(k) = pressure_devptr[k];
            column_temp_t(k) = amrex::min(temp_devptr[k], Real(273.16));
        } else {
            Real MassTheta = density_devptr[k]*theta_devptr[k];
            Real pressure = getPressureFromRhoTheta(MassTheta, vapor_devptr[k]);
            column_pressure_t(k) = sam_pascal_to_mbar(pressure);
            column_temp_t(k) = amrex::min(getTempFromRhoRhoTheta(density_devptr[k], MassTheta, vapor_devptr[k]),
                                     Real(273.16));
        }
    });

    if(round(gamma_3) != 2) {
        amrex::Abort("cannot compute gamma-function in Microphysics::Init");
    }

    const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
    ParallelFor(nlev, [=] AMREX_GPU_DEVICE (int k) noexcept
    {
        const SAMLevelCoeffs row =
            sam_build_level_coeffs(column_density_t(k), column_temp_t(k),
                                        gamma_rain1, gamma_rain2, gamma_snow1, gamma_snow2, gamma_grau1, gamma_grau2,
                                        saturation_formula);
        rain_cloud_acc_t(k) = row.kernel_cr;
        snow_ice_acc_t(k) = row.kernel_is;
        snow_cloud_acc_t(k) = row.kernel_cs;
        ice_factor_t(k) = row.ice_scale;
        snow_evap1_t(k) = row.vent_s_sqrt;
        snow_evap2_t(k) = row.vent_s_pow;
        grau_ice_acc_t(k) = row.kernel_ig;
        grau_cloud_acc_t(k) = row.kernel_cg;
        grau_evap1_t(k) = row.vent_g_sqrt;
        grau_evap2_t(k) = row.vent_g_pow;
        rain_evap1_t(k) = row.vent_r_sqrt;
        rain_evap2_t(k) = row.vent_r_pow;
    });
}

SAMLevelCoeffs
SAM::FetchLevelCoeffs (const int k) const
{
    AMREX_ALWAYS_ASSERT(k >= zlo && k <= zhi);

    SAMLevelCoeffs row{};
    row.kernel_cr = gather_host_value(kernel_cr, zlo, zhi, k);
    row.kernel_is = gather_host_value(kernel_is, zlo, zhi, k);
    row.kernel_cs = gather_host_value(kernel_cs, zlo, zhi, k);
    row.ice_scale = gather_host_value(ice_scale, zlo, zhi, k);
    row.vent_s_sqrt = gather_host_value(vent_s_sqrt, zlo, zhi, k);
    row.vent_s_pow = gather_host_value(vent_s_pow, zlo, zhi, k);
    row.kernel_ig = gather_host_value(kernel_ig, zlo, zhi, k);
    row.kernel_cg = gather_host_value(kernel_cg, zlo, zhi, k);
    row.vent_g_sqrt = gather_host_value(vent_g_sqrt, zlo, zhi, k);
    row.vent_g_pow = gather_host_value(vent_g_pow, zlo, zhi, k);
    row.vent_r_sqrt = gather_host_value(vent_r_sqrt, zlo, zhi, k);
    row.vent_r_pow = gather_host_value(vent_r_pow, zlo, zhi, k);
    return row;
}
