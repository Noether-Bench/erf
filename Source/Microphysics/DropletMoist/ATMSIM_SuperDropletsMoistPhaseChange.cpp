#include "ATMSIM_DropletMoist.H"
#include "ATMSIM_STATE_LAW.H"


using namespace amrex;

static void fill_vapor_sat_ratio (MultiFab& a_sat_fraction,
                                  const MultiFab& a_vapor_mix,
                                  const MultiFab& a_temp_mf,
                                  const MultiFab& a_press_mf,
                                  const SubstanceMaterial& a_species_props )
{
    a_species_props.fillVaporFraction(a_sat_fraction, a_temp_mf, a_press_mf);
    for (MFIter mfi(a_sat_fraction); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();
        bx.grow( a_sat_fraction.nGrowVect() );
        const Array4<Real>& snow_frac_arr = a_sat_fraction.array(mfi);
        const Array4<Real const>& vapor_arr = a_vapor_mix.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        { snow_frac_arr(i,j,k,0) = (snow_frac_arr(i,j,k,0) > Real(0) ? vapor_arr(i,j,k,0) / snow_frac_arr(i,j,k,0) : Real(0)); });
    }
    a_sat_fraction.FillBoundary();
}

void DropletMoist::phaseTransfer ( const Real& a_step_size,
                                       const Vector<std::unique_ptr<MultiFab>>& a_z,
                                       const int a_lev )
{
    BL_PROFILE("DropletMoist::phaseTransfer()");
    const bool anelastic_ref = level_is_anelastic(a_lev);
    const Real rdOverCp = m_rdOverCp;
    auto phase_change_timestep = a_step_size / static_cast<Real>(m_num_substeps_phase_shift);

    iMultiFab fine_mask = fineCoverMask(a_lev);

    for (int substep = 0; substep < m_num_substeps_phase_shift; substep++) {

        if (m_with_cold_phase) { phaseTransfer_fusion_water(phase_change_timestep, a_z, a_lev, fine_mask); }

        phaseTransfer_condense_water(phase_change_timestep, a_z, a_lev, fine_mask);

        if (m_with_cold_phase) { phaseTransfer_deposit_ice(phase_change_timestep, a_z, a_lev, fine_mask); }

        for (int is = m_kind_start; is < m_num_kinds; is++) {
            phaseTransfer_condense_species(is, phase_change_timestep, a_z, a_lev, fine_mask);
        }

        const auto& ghost_vec = (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]).nGrowVect();
        for (MFIter mfi(*m_mic_fabs[a_lev][MicVar_Droplet::temperature], TilingIfNotGPU()); mfi.isValid(); ++mfi) {

            Box bx = mfi.tilebox();
            bx.grow(ghost_vec);

            const Array4<Real>& tstar_view = m_mic_fabs[a_lev][MicVar_Droplet::temperature]->array(mfi);
            const Array4<Real>& scalar_view_arr = m_mic_fabs[a_lev][MicVar_Droplet::pressure]->array(mfi);

            const Array4<Real const>& rho_fab_view = m_mic_fabs[a_lev][MicVar_Droplet::rho]->const_array(mfi);
            const Array4<Real const>& pot_temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::pottemp]->const_array(mfi);
            const Array4<Real const>& vapor_arr = m_mic_fabs[a_lev][MicVar_Droplet::q_v]->const_array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (anelastic_ref) {
                    tstar_view(i,j,k,0) = getTempFromPressureTheta(scalar_view_arr(i,j,k,0), pot_temp_arr(i,j,k,0), rdOverCp);
                } else {
                    tstar_view(i,j,k,0) = getTempFromRhoRhoTheta( rho_fab_view(i,j,k,0),
                                                   rho_fab_view(i,j,k,0)*pot_temp_arr(i,j,k,0),
                                                   vapor_arr(i,j,k,0) );
                    scalar_view_arr(i,j,k,0) = getPressureFromRhoTheta( rho_fab_view(i,j,k,0)*pot_temp_arr(i,j,k,0),
                                               vapor_arr(i,j,k,0) );
                }
            });
        }

        for (int is = 0; is < m_num_kinds; is++) {
            auto& species = m_kinds[is];
            auto& species_props = m_droplet_container->lookupSpeciesMaterial(species);

            MultiFab *vapor_mix_ptr, *sat_ratio_ptr;
            if (is == m_water_slot) {
                AMREX_ALWAYS_ASSERT(species==Substance::Name::H2O);
                vapor_mix_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_v].get();
                sat_ratio_ptr = m_mic_fabs[a_lev][MicVar_Droplet::water_sat].get();
            } else if (is == m_ice_slot) {
                AMREX_ALWAYS_ASSERT(species==Substance::Name::ice);
                vapor_mix_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_v].get();
                sat_ratio_ptr = m_mic_fabs[a_lev][MicVar_Droplet::ice_sat].get();
            } else {
                vapor_mix_ptr = m_mic_fabs[a_lev][s_vapor_slot(is,m_kind_start)].get();
                sat_ratio_ptr = m_mic_fabs[a_lev][s_sat_slot(is,m_kind_start)].get();
            }

            fill_vapor_sat_ratio( (*sat_ratio_ptr),
                              (*vapor_mix_ptr),
                              (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                              (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                              species_props );

        }

    }
}

void DropletMoist::phaseTransfer_condense_water ( const Real& a_step_size,
                                            const Vector<std::unique_ptr<MultiFab>>& a_z,
                                            const int a_lev,
                                            const iMultiFab& fine_mask )
{
    BL_PROFILE("DropletMoist::phaseTransfer_condense_water()");
    const bool anelastic_ref = level_is_anelastic(a_lev);
    const Real rdOverCp = m_rdOverCp;

    auto& species = m_kinds[m_water_slot];
    auto& species_props = m_droplet_container->lookupSpeciesMaterial(species);
    bool is_aqueous = species_props.m_is_aqueous;

    AMREX_ALWAYS_ASSERT(species == Substance::Name::H2O);
    AMREX_ALWAYS_ASSERT(is_aqueous);

    auto* vapor_mix_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_v].get();
    auto* cloud_mix_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_c].get();
    auto* rain_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_r].get();
    auto* total_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_t].get();
    auto* sat_ratio_ptr = m_mic_fabs[a_lev][MicVar_Droplet::water_sat].get();

    MultiFab mf_sat_press_species(   m_mic_fabs[a_lev][MicVar_Droplet::pressure]->boxArray(),
                                m_mic_fabs[a_lev][MicVar_Droplet::pressure]->DistributionMap(),
                                1,
                                m_mic_fabs[a_lev][MicVar_Droplet::pressure]->nGrowVect() );
    species_props.fillVaporPressure( mf_sat_press_species,
                                           (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]) );
    mf_sat_press_species.FillBoundary();

    fill_vapor_sat_ratio( (*sat_ratio_ptr),
                      (*vapor_mix_ptr),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                      species_props );

    fillCloudRainWater(*a_z[a_lev]);

    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto total_water_arr = total_ptr->array(mfi);
        auto vapor_arr = vapor_mix_ptr->const_array(mfi);
        auto cond_water_view = cloud_mix_ptr->const_array(mfi);
        auto mix_ratio_arr = rain_ptr->const_array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        { total_water_arr(i,j,k) = vapor_arr(i,j,k) + cond_water_view(i,j,k) + mix_ratio_arr(i,j,k); });
    }

    m_droplet_container->PhaseExchange_LV ( a_lev,
                                      a_step_size,
                                      m_kinds[m_water_slot],
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                                      mf_sat_press_species,
                                      (*sat_ratio_ptr),
                                      a_z,
                                      is_aqueous );

    fillCloudRainWater(*a_z[a_lev]);

    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto total_water_arr = total_ptr->const_array(mfi);
        auto vapor_arr = vapor_mix_ptr->array(mfi);
        auto cond_water_view = cloud_mix_ptr->array(mfi);
        auto mix_ratio_arr = rain_ptr->array(mfi);

        auto pot_temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::pottemp]->array(mfi);
        auto temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::temperature]->const_array(mfi);
        auto scalar_view_arr = m_mic_fabs[a_lev][MicVar_Droplet::pressure]->const_array(mfi);
        auto cloud_tend_arr = m_mic_fabs[a_lev][MicVar_Droplet::cloud_rate]->array(mfi);

        auto mask_arr = fine_mask.const_array(mfi);

        auto cond_latent_factor = species_props.m_vaporization_heat / m_heat_cap;

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (mask_arr(i,j,k) == 0) { return; }
            auto vapor_old = vapor_arr(i,j,k);
            auto qw = cond_water_view(i,j,k) + mix_ratio_arr(i,j,k);
            if (qw > total_water_arr(i,j,k)) {
                vapor_arr(i,j,k) = 0.0;
                if (mix_ratio_arr(i,j,k) > total_water_arr(i,j,k)) {
                    cond_water_view(i,j,k) = 0.0;
                    mix_ratio_arr(i,j,k) = total_water_arr(i,j,k);
                } else {
                    cond_water_view(i,j,k) = total_water_arr(i,j,k) - mix_ratio_arr(i,j,k);
                }
            } else {
                vapor_arr(i,j,k) = total_water_arr(i,j,k) - qw;
            }

            AMREX_ALWAYS_ASSERT(mix_ratio_arr(i,j,k) >= 0.0);
            AMREX_ALWAYS_ASSERT(vapor_arr(i,j,k) >= 0.0);
            AMREX_ALWAYS_ASSERT(cond_water_view(i,j,k) >= 0.0);

            cloud_tend_arr(i,j,k) = - (vapor_arr(i,j,k) - vapor_old) / a_step_size;

            auto theta_per_temp = droplet_theta_per_temperature(
                pot_temp_arr(i,j,k), temp_arr(i,j,k), scalar_view_arr(i,j,k), rdOverCp, anelastic_ref);
            pot_temp_arr(i,j,k) += theta_per_temp * cond_latent_factor * (vapor_old-vapor_arr(i,j,k));
        });
    }

}

void DropletMoist::phaseTransfer_condense_species ( const int a_field_indices,
                                            const Real& a_step_size,
                                            const Vector<std::unique_ptr<MultiFab>>& a_z,
                                            const int a_lev,
                                            const iMultiFab& fine_mask )
{
    BL_PROFILE("DropletMoist::phaseTransfer_condense_species()");
    const bool anelastic_ref = level_is_anelastic(a_lev);
    const Real rdOverCp = m_rdOverCp;

    auto& species = m_kinds[a_field_indices];
    auto& species_props = m_droplet_container->lookupSpeciesMaterial(species);
    bool is_aqueous = species_props.m_is_aqueous;

    AMREX_ALWAYS_ASSERT((species!=Substance::Name::ice) || (species!=Substance::Name::H2O));

    auto* vapor_mix_ptr = m_mic_fabs[a_lev][s_vapor_slot(a_field_indices,m_kind_start)].get();
    auto* cloud_mix_ptr = m_mic_fabs[a_lev][s_cloud_slot(a_field_indices,m_kind_start)].get();
    auto* total_ptr = m_mic_fabs[a_lev][s_total_slot(a_field_indices,m_kind_start)].get();
    auto* sat_ratio_ptr = m_mic_fabs[a_lev][s_sat_slot(a_field_indices,m_kind_start)].get();

    MultiFab mf_sat_press_species(   m_mic_fabs[a_lev][MicVar_Droplet::pressure]->boxArray(),
                                m_mic_fabs[a_lev][MicVar_Droplet::pressure]->DistributionMap(),
                                1,
                                m_mic_fabs[a_lev][MicVar_Droplet::pressure]->nGrowVect() );
    species_props.fillVaporPressure( mf_sat_press_species,
                                           (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]) );
    mf_sat_press_species.FillBoundary();

    fill_vapor_sat_ratio( (*sat_ratio_ptr),
                      (*vapor_mix_ptr),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                      species_props );

    fillCloudSpecies(a_field_indices, *a_z[a_lev]);

    fillTotalSpecies(a_field_indices);

    m_droplet_container->PhaseExchange_LV ( a_lev,
                                      a_step_size,
                                      m_kinds[a_field_indices],
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                                      mf_sat_press_species,
                                      (*sat_ratio_ptr),
                                      a_z,
                                      is_aqueous );

    fillCloudSpecies(a_field_indices, *a_z[a_lev]);

    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto total_water_arr = total_ptr->const_array(mfi);
        auto vapor_arr = vapor_mix_ptr->array(mfi);
        auto cond_water_view = cloud_mix_ptr->array(mfi);

        auto pot_temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::pottemp]->array(mfi);
        auto temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::temperature]->const_array(mfi);
        auto scalar_view_arr = m_mic_fabs[a_lev][MicVar_Droplet::pressure]->const_array(mfi);
        auto lat_heat_over_cp = species_props.m_vaporization_heat / m_heat_cap;

        auto mask_arr = fine_mask.const_array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (mask_arr(i,j,k) == 0) { return; }
            auto vapor_old = vapor_arr(i,j,k);
            if (cond_water_view(i,j,k) > total_water_arr(i,j,k)) {
                vapor_arr(i,j,k) = 0.0;
                cond_water_view(i,j,k) = total_water_arr(i,j,k);
            } else {
                vapor_arr(i,j,k) = total_water_arr(i,j,k) - cond_water_view(i,j,k);
            }
            AMREX_ALWAYS_ASSERT(vapor_arr(i,j,k) >= 0.0);
            AMREX_ALWAYS_ASSERT(cond_water_view(i,j,k) >= 0.0);

            auto theta_per_temp = droplet_theta_per_temperature(
                pot_temp_arr(i,j,k), temp_arr(i,j,k), scalar_view_arr(i,j,k), rdOverCp, anelastic_ref);
            pot_temp_arr(i,j,k) += theta_per_temp * lat_heat_over_cp * (vapor_old-vapor_arr(i,j,k));
        });

    }
}

void DropletMoist::phaseTransfer_fusion_water ( const Real& a_step_size,
                                            const Vector<std::unique_ptr<MultiFab>>& a_z,
                                            const int a_lev,
                                            const iMultiFab& fine_mask )
{
    BL_PROFILE("DropletMoist::phaseTransfer_fusion_water()");
    const bool anelastic_ref = level_is_anelastic(a_lev);
    const Real rdOverCp = m_rdOverCp;

    auto& species = m_kinds[m_water_slot];
    auto& species_props = m_droplet_container->lookupSpeciesMaterial(species);
    bool is_aqueous = species_props.m_is_aqueous;

    AMREX_ALWAYS_ASSERT(species == Substance::Name::H2O);
    AMREX_ALWAYS_ASSERT(is_aqueous);

    auto* vapor_mix_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_v].get();
    auto* cloud_mix_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_c].get();
    auto* rain_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_r].get();
    auto* ice_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_i].get();
    auto* snow_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_s].get();
    auto* graupel_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_g].get();
    auto* total_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_t].get();
    auto* sat_ratio_ptr = m_mic_fabs[a_lev][MicVar_Droplet::water_sat].get();

    fill_vapor_sat_ratio( (*sat_ratio_ptr),
                      (*vapor_mix_ptr),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                      species_props );

    fillCloudRainWater(*a_z[a_lev]);
    fillFrozenWater(*a_z[a_lev]);

    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto total_water_arr = total_ptr->array(mfi);
        auto cond_water_view = cloud_mix_ptr->const_array(mfi);
        auto mix_ratio_arr = rain_ptr->const_array(mfi);
        auto ice_mixratio_arr = ice_ptr->const_array(mfi);
        auto snow_view_qs = snow_ptr->const_array(mfi);
        auto qg_view = graupel_ptr->const_array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            total_water_arr(i,j,k) =   cond_water_view(i,j,k) + mix_ratio_arr(i,j,k)
                            + ice_mixratio_arr(i,j,k) + snow_view_qs(i,j,k) + qg_view(i,j,k);
        });
    }

    MultiFab moist_density_fab(  m_mic_fabs[a_lev][MicVar_Droplet::rho]->boxArray(),
                                m_mic_fabs[a_lev][MicVar_Droplet::rho]->DistributionMap(),
                                1,
                                m_mic_fabs[a_lev][MicVar_Droplet::rho]->nGrowVect() );
    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());
        auto vapor_arr = vapor_mix_ptr->const_array(mfi);
        auto rho_fab_view = m_mic_fabs[a_lev][MicVar_Droplet::rho]->const_array(mfi);
        auto moist_rho_view = moist_density_fab.array(mfi);
        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                     { moist_rho_view(i,j,k) = (1.0+vapor_arr(i,j,k)) * rho_fab_view(i,j,k); } );
    }
    moist_density_fab.FillBoundary();

    m_droplet_container->PhaseExchange_SL ( a_lev,
                                      a_step_size,
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                                      (*sat_ratio_ptr),
                                      moist_density_fab,
                                      a_z );

    fillCloudRainWater(*a_z[a_lev]);

    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto total_water_arr = total_ptr->const_array(mfi);
        auto cond_water_view = cloud_mix_ptr->const_array(mfi);
        auto mix_ratio_arr = rain_ptr->const_array(mfi);
        auto ice_mixratio_arr = ice_ptr->const_array(mfi);
        auto snow_view_qs = snow_ptr->const_array(mfi);
        auto qg_view = graupel_ptr->const_array(mfi);

        auto pot_temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::pottemp]->array(mfi);
        auto temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::temperature]->const_array(mfi);
        auto scalar_view_arr = m_mic_fabs[a_lev][MicVar_Droplet::pressure]->const_array(mfi);

        auto mask_arr = fine_mask.const_array(mfi);

        auto cond_latent_factor = species_props.m_fusion_heat / m_heat_cap;

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (mask_arr(i,j,k) == 0) { return; }
            auto q_aqueous = cond_water_view(i,j,k) + mix_ratio_arr(i,j,k);

            auto q_frozen  = ice_mixratio_arr(i,j,k) + snow_view_qs(i,j,k) + qg_view(i,j,k);
            auto q_aqueous_old = total_water_arr(i,j,k) - q_frozen;

            auto dq_aqueous = q_aqueous_old - q_aqueous;

            auto theta_per_temp = droplet_theta_per_temperature(
                pot_temp_arr(i,j,k), temp_arr(i,j,k), scalar_view_arr(i,j,k), rdOverCp, anelastic_ref);
            pot_temp_arr(i,j,k) += theta_per_temp * cond_latent_factor * dq_aqueous;
        });
    }

    fillFrozenWater(*a_z[a_lev]);
}

void DropletMoist::phaseTransfer_deposit_ice ( const Real& a_step_size,
                                            const Vector<std::unique_ptr<MultiFab>>& a_z,
                                            const int a_lev,
                                            const iMultiFab& fine_mask )
{
    BL_PROFILE("DropletMoist::phaseTransfer_deposit_ice()");
    const bool anelastic_ref = level_is_anelastic(a_lev);
    const Real rdOverCp = m_rdOverCp;

    auto& species = m_kinds[m_ice_slot];
    auto& species_props = m_droplet_container->lookupSpeciesMaterial(species);
    AMREX_ALWAYS_ASSERT(species == Substance::Name::ice);

    auto* vapor_mix_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_v].get();
    auto* ice_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_i].get();
    auto* graupel_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_g].get();
    auto* snow_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_s].get();
    auto* total_ptr = m_mic_fabs[a_lev][MicVar_Droplet::q_t].get();
    auto* sat_ratio_ptr = m_mic_fabs[a_lev][MicVar_Droplet::ice_sat].get();

    MultiFab moist_density_fab(  m_mic_fabs[a_lev][MicVar_Droplet::rho]->boxArray(),
                                m_mic_fabs[a_lev][MicVar_Droplet::rho]->DistributionMap(),
                                1,
                                m_mic_fabs[a_lev][MicVar_Droplet::rho]->nGrowVect() );
    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto vapor_arr = vapor_mix_ptr->const_array(mfi);
        auto rho_fab_view = m_mic_fabs[a_lev][MicVar_Droplet::rho]->const_array(mfi);
        auto moist_rho_view = moist_density_fab.array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                     { moist_rho_view(i,j,k) = (1.0+vapor_arr(i,j,k)) * rho_fab_view(i,j,k); } );
    }
    moist_density_fab.FillBoundary();

    MultiFab mf_sat_press_species(   m_mic_fabs[a_lev][MicVar_Droplet::pressure]->boxArray(),
                                m_mic_fabs[a_lev][MicVar_Droplet::pressure]->DistributionMap(),
                                1,
                                m_mic_fabs[a_lev][MicVar_Droplet::pressure]->nGrowVect() );
    species_props.fillVaporPressure( mf_sat_press_species,
                                           (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]) );
    mf_sat_press_species.FillBoundary();

    MultiFab mf_sat_press_water(  m_mic_fabs[a_lev][MicVar_Droplet::pressure]->boxArray(),
                                  m_mic_fabs[a_lev][MicVar_Droplet::pressure]->DistributionMap(),
                                  1,
                                  m_mic_fabs[a_lev][MicVar_Droplet::pressure]->nGrowVect() );
    {
        auto& species_mat_w = m_droplet_container->lookupSpeciesMaterial(m_kinds[m_water_slot]);
        species_mat_w.fillVaporPressure( mf_sat_press_water,
                                               (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]) );
    }
    for (MFIter mfi(mf_sat_press_water, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();
        bx.grow( mf_sat_press_water.nGrowVect() );
        auto press_ratio_water_arr = mf_sat_press_water.array(mfi);
        auto sat_press_species_arr = mf_sat_press_species.array(mfi);
        ParallelFor( bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                     { press_ratio_water_arr(i,j,k) /= sat_press_species_arr(i,j,k); } );
    }
    mf_sat_press_water.FillBoundary();

    fill_vapor_sat_ratio( (*sat_ratio_ptr),
                      (*vapor_mix_ptr),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                      (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                      species_props );

    fillFrozenWater(*a_z[a_lev]);

    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto total_water_arr = total_ptr->array(mfi);
        auto vapor_arr = vapor_mix_ptr->const_array(mfi);
        auto ice_mixratio_arr = ice_ptr->const_array(mfi);
        auto qg_view = graupel_ptr->const_array(mfi);
        auto snow_view_qs = snow_ptr->const_array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        { total_water_arr(i,j,k) = vapor_arr(i,j,k) + ice_mixratio_arr(i,j,k) + qg_view(i,j,k) + snow_view_qs(i,j,k); });
    }

    m_droplet_container->PhaseExchange_SV ( a_lev,
                                      a_step_size,
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::rho]),
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::temperature]),
                                      (*m_mic_fabs[a_lev][MicVar_Droplet::pressure]),
                                      moist_density_fab,
                                      mf_sat_press_species,
                                      mf_sat_press_water,
                                      (*sat_ratio_ptr),
                                      a_z );

    fillFrozenWater(*a_z[a_lev]);

    for ( MFIter mfi(*vapor_mix_ptr); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(vapor_mix_ptr->nGrowVect());

        auto total_water_arr = total_ptr->const_array(mfi);
        auto vapor_arr = vapor_mix_ptr->array(mfi);
        auto ice_mixratio_arr = ice_ptr->array(mfi);
        auto qg_view = graupel_ptr->array(mfi);
        auto snow_view_qs = snow_ptr->array(mfi);

        auto pot_temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::pottemp]->array(mfi);
        auto temp_arr = m_mic_fabs[a_lev][MicVar_Droplet::temperature]->const_array(mfi);
        auto scalar_view_arr = m_mic_fabs[a_lev][MicVar_Droplet::pressure]->const_array(mfi);

        auto mask_arr = fine_mask.const_array(mfi);

        auto cond_latent_factor = species_props.m_vaporization_heat / m_heat_cap;

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (mask_arr(i,j,k) == 0) { return; }
            auto vapor_old = vapor_arr(i,j,k);
            auto qw = ice_mixratio_arr(i,j,k) + qg_view(i,j,k) + snow_view_qs(i,j,k);
            if (qw > total_water_arr(i,j,k)) {
                vapor_arr(i,j,k) = 0.0;
                if (qg_view(i,j,k) + snow_view_qs(i,j,k) > total_water_arr(i,j,k)) {
                    ice_mixratio_arr(i,j,k) = 0.0;
                    if (snow_view_qs(i,j,k) > total_water_arr(i,j,k)) {
                        qg_view(i,j,k) = 0.0;
                        snow_view_qs(i,j,k) = total_water_arr(i,j,k);
                    } else {
                        qg_view(i,j,k) = total_water_arr(i,j,k) - snow_view_qs(i,j,k);
                    }
                } else {
                    ice_mixratio_arr(i,j,k) = total_water_arr(i,j,k) - (qg_view(i,j,k) + snow_view_qs(i,j,k));
                }
            } else {
                vapor_arr(i,j,k) = total_water_arr(i,j,k) - qw;
            }

            AMREX_ALWAYS_ASSERT(vapor_arr(i,j,k) >= 0.0);
            AMREX_ALWAYS_ASSERT(ice_mixratio_arr(i,j,k) >= 0.0);
            AMREX_ALWAYS_ASSERT(qg_view(i,j,k) >= 0.0);
            AMREX_ALWAYS_ASSERT(snow_view_qs(i,j,k) >= 0.0);

            auto theta_per_temp = droplet_theta_per_temperature(
                pot_temp_arr(i,j,k), temp_arr(i,j,k), scalar_view_arr(i,j,k), rdOverCp, anelastic_ref);
            pot_temp_arr(i,j,k) += theta_per_temp * cond_latent_factor * (vapor_old-vapor_arr(i,j,k));
        });
    }

}
