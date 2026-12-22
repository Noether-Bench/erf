#include "ATMSIM_DropletMoist.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_GroundLayerRestrict.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_LengthScaleCellSize.H"
#include "AtmSim_MicrophysicsUtils.H"


using namespace amrex;

void DropletMoist::AllocateMicFields (const int a_lev, const MultiFab& a_conserved)
{
    BL_PROFILE("DropletMoist::AllocateMicFields()");

    if (a_lev >= static_cast<int>(m_mic_fabs.size())) {
        m_mic_fabs.resize(a_lev + 1);
    }

    const int num_var_names = MicVar_Droplet::VarCount
                        + (m_num_kinds-1) * MicVar_Droplet_Species::VarCount
                        + m_num_aerosol_kinds * MicVar_Droplet_Aerosols::VarCount;

    bool must_realloc = false;
    if (m_mic_fabs[a_lev].empty()) {
        must_realloc = true;
    } else if (static_cast<int>(m_mic_fabs[a_lev].size()) <= MicVar_Droplet::rho ||
               !m_mic_fabs[a_lev][MicVar_Droplet::rho] ||
               m_mic_fabs[a_lev][MicVar_Droplet::rho]->nGrowVect() != a_conserved.nGrowVect() ||
               m_mic_fabs[a_lev][MicVar_Droplet::rho]->boxArray() != a_conserved.boxArray() ||
               m_mic_fabs[a_lev][MicVar_Droplet::rho]->DistributionMap() != a_conserved.DistributionMap()) {
        must_realloc = true;
    }

    if (must_realloc) {
        const std::vector<int> accum = bottomMassAccumIdx();
        std::vector<std::shared_ptr<MultiFab>> prior_mass_fabs(accum.size());
        for (std::size_t n = 0; n < accum.size(); ++n) {
            if (accum[n] < static_cast<int>(m_mic_fabs[a_lev].size())) {
                prior_mass_fabs[n] = m_mic_fabs[a_lev][accum[n]];
            }
        }
        const bool has_coarse_parent = (a_lev > 0) && m_droplet_container && (a_lev <= m_droplet_container->maxLevel())
                              && (a_lev-1 < static_cast<int>(m_mic_fabs.size()))
                              && !m_mic_fabs[a_lev-1].empty();
        const IntVect rr = has_coarse_parent ? refRatioUnder(a_lev) : IntVect(1);
        auto coarse = [&] (int v) -> MultiFab* {
            return (has_coarse_parent && v < static_cast<int>(m_mic_fabs[a_lev-1].size()))
                 ? m_mic_fabs[a_lev-1][v].get() : nullptr;
        };

        m_mic_fabs[a_lev].resize(num_var_names);
        for (int i = 0; i < num_var_names; i++) {
            m_mic_fabs[a_lev][i] = std::make_shared<MultiFab>(
                a_conserved.boxArray(), a_conserved.DistributionMap(),
                1, a_conserved.nGrowVect());
            m_mic_fabs[a_lev][i]->setVal(0.0);
        }

        const Real share = Real(1) / static_cast<Real>(rr[0] * rr[1]);
        for (std::size_t n = 0; n < accum.size(); ++n) {
            if (accum[n] >= num_var_names) { continue; }
            MultiFab& mf = *m_mic_fabs[a_lev][accum[n]];
            if (coarse(accum[n])) {
                bottomFillFromCoarse(mf, *coarse(accum[n]), rr, bottomK(a_lev), bottomK(a_lev-1), share);
            }
            if (prior_mass_fabs[n]) { mf.ParallelCopy(*prior_mass_fabs[n], 0, 0, 1); }
        }
    }
}

int DropletMoist::bottomK (const int a_lev) const
{
    return (m_droplet_container && a_lev < m_droplet_container->numLevels())
         ? m_droplet_container->Geom(a_lev).Domain().smallEnd(2) : m_geom.Domain().smallEnd(2);
}

IntVect DropletMoist::refRatioUnder (const int a_lev) const
{
    return (m_droplet_container && a_lev >= 1 && a_lev <= m_droplet_container->maxLevel())
         ? m_droplet_container->GetParGDB()->refRatio(a_lev-1) : IntVect(2);
}

void DropletMoist::ClearLevel (const int a_lev)
{
    if (a_lev < static_cast<int>(m_mic_fabs.size())) { m_mic_fabs[a_lev].clear(); }
}

std::vector<int> DropletMoist::bottomMassAccumIdx () const
{
    std::vector<int> idx;
    for (int is = m_kind_start; is < m_num_kinds; is++) { idx.push_back(s_accum_slot(is,m_kind_start)); }
    for (int ia = 0; ia < m_num_aerosol_kinds; ia++) { idx.push_back(aerosol_accum_slot(m_num_nonmoist_kinds,ia)); }
    return idx;
}

void DropletMoist::PrepareMoistLevel (const int a_lev, const MultiFab& a_conserved)
{
    BL_PROFILE("DropletMoist::PrepareMoistLevel()");
    AllocateMicFields(a_lev, a_conserved);
}

iMultiFab DropletMoist::fineCoverMask (const int a_lev) const
{
    BL_PROFILE("DropletMoist::fineCoverMask()");

    AMREX_ALWAYS_ASSERT(a_lev >= 0 && a_lev < static_cast<int>(m_mic_fabs.size()));
    const auto& cba = m_mic_fabs[a_lev][MicVar_Droplet::rho]->boxArray();
    const auto& cdm = m_mic_fabs[a_lev][MicVar_Droplet::rho]->DistributionMap();
    const IntVect ng = m_mic_fabs[a_lev][MicVar_Droplet::rho]->nGrowVect();

    const int finer_lev = a_lev + 1;
    const bool has_fine = (m_droplet_container &&
                           finer_lev < m_droplet_container->numLevels() &&
                           !m_droplet_container->ParticleBoxArray(finer_lev).empty());
    if (!has_fine) {
        iMultiFab mask(cba, cdm, 1, ng);
        mask.setVal(1);
        return mask;
    }

    const auto& fba = m_droplet_container->ParticleBoxArray(finer_lev);
    const IntVect rr = m_droplet_container->GetParGDB()->refRatio(a_lev);
    const Periodicity period = m_droplet_container->Geom(a_lev).periodicity();
    return makeFineMask(cba, cdm, ng, fba, rr, period, 1, 0);
}

void DropletMoist::Import_State_to_Micro (const MultiFab& a_conserved)
{
    Import_State_to_Micro(a_conserved, nullptr);
}

void DropletMoist::Import_State_to_Micro (const MultiFab& a_conserved,
                                             const MultiFab* background_state)
{
    BL_PROFILE("DropletMoist::Import_State_to_Micro()");

    const int lev = m_active_level;
    const bool anelastic_ref = level_is_anelastic(lev);
    const Real rdOverCp = m_rdOverCp;
    if (anelastic_ref) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(background_state != nullptr,
                                         "BaseDensityWeighted SDM requires hydrostatic base pressure");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            background_state->boxArray() == a_conserved.boxArray() &&
            background_state->DistributionMap() == a_conserved.DistributionMap() &&
            background_state->nComp() > ReferenceProfile::pbase_comp &&
            background_state->nGrowVect().allGE(a_conserved.nGrowVect()),
            "BaseDensityWeighted SDM base state must match the conserved layout and cover its ghosts");
    }
    AllocateMicFields(lev, a_conserved);

    const auto& ghost_vec = a_conserved.nGrowVect();

    for ( MFIter mfi(a_conserved); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();
        bx.grow(ghost_vec);
        auto cons_states_view = a_conserved.const_array(mfi);

        {
            auto rho_fab_view = m_mic_fabs[lev][MicVar_Droplet::rho]->array(mfi);
            auto pot_temp_arr = m_mic_fabs[lev][MicVar_Droplet::pottemp]->array(mfi);
            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (anelastic_ref) {
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                        Math::isfinite(cons_states_view(i,j,k,ConsDensity_comp)) &&
                        cons_states_view(i,j,k,ConsDensity_comp) > Real(0) &&
                        Math::isfinite(cons_states_view(i,j,k,RhoPotTemp_comp)) &&
                        Math::isfinite(cons_states_view(i,j,k,RhoMoist1_comp)),
                        "BaseDensityWeighted SDM requires positive dry density and finite thermodynamic inputs");
                }
                rho_fab_view(i,j,k) = cons_states_view(i,j,k,ConsDensity_comp);
                pot_temp_arr(i,j,k) = cons_states_view(i,j,k,RhoPotTemp_comp)/cons_states_view(i,j,k,ConsDensity_comp);
            });
        }

        {
            auto qtotal_view = m_mic_fabs[lev][MicVar_Droplet::q_t]->array(mfi);
            auto qvapor_view = m_mic_fabs[lev][MicVar_Droplet::q_v]->array(mfi);
            auto qcloud_view = m_mic_fabs[lev][MicVar_Droplet::q_c]->array(mfi);
            auto qice_view = m_mic_fabs[lev][MicVar_Droplet::q_i]->array(mfi);
            auto qrain_view = m_mic_fabs[lev][MicVar_Droplet::q_r]->array(mfi);
            auto qsnow_view = m_mic_fabs[lev][MicVar_Droplet::q_s]->array(mfi);
            auto qgraup_view = m_mic_fabs[lev][MicVar_Droplet::q_g]->array(mfi);
            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real recip_density = Real(1.0) / cons_states_view(i,j,k,ConsDensity_comp);
                qvapor_view(i,j,k) = cons_states_view(i,j,k,RhoMoist1_comp) * recip_density;
                qcloud_view(i,j,k) = cons_states_view(i,j,k,RhoMoist2_comp) * recip_density;
                qice_view(i,j,k) = cons_states_view(i,j,k,RhoMoist3_comp) * recip_density;
                qrain_view(i,j,k) = cons_states_view(i,j,k,RhoMoist4_comp) * recip_density;
                qsnow_view(i,j,k) = cons_states_view(i,j,k,RhoMoist5_comp) * recip_density;
                qgraup_view(i,j,k) = cons_states_view(i,j,k,RhoMoist6_comp) * recip_density;
                qtotal_view(i,j,k) = qvapor_view(i,j,k) + qcloud_view(i,j,k)
                                 + qice_view(i,j,k) + qrain_view(i,j,k)
                                 + qsnow_view(i,j,k) + qgraup_view(i,j,k);
            });
        }

        for (int is = m_kind_start; is < m_num_kinds; is++) {
            auto qvapor_view = m_mic_fabs[lev][s_vapor_slot(is,m_kind_start)]->array(mfi);
            auto qtotal_view = m_mic_fabs[lev][s_total_slot(is,m_kind_start)]->array(mfi);
            auto qcloud_view = m_mic_fabs[lev][s_cloud_slot(is,m_kind_start)]->const_array(mfi);
            auto vap_comp_index = q_vapor_slot(is,m_kind_start);
            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                qvapor_view(i,j,k) = cons_states_view(i,j,k,vap_comp_index) / cons_states_view(i,j,k,ConsDensity_comp);
                qtotal_view(i,j,k) = qvapor_view(i,j,k) + qcloud_view(i,j,k);
            });
        }
    }

    for (MFIter mfi(*m_mic_fabs[lev][MicVar_Droplet::temperature], TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(ghost_vec);

        const Array4<Real      >& tstar_view  = m_mic_fabs[lev][MicVar_Droplet::temperature]->array(mfi);
        const Array4<Real      >& scalar_view_arr  = m_mic_fabs[lev][MicVar_Droplet::pressure]->array(mfi);
        const Array4<Real const>& cons_state_arr  = a_conserved.const_array(mfi);
        const Array4<Real const>& vapor_arr = m_mic_fabs[lev][MicVar_Droplet::q_v]->const_array(mfi);
        const auto base = anelastic_ref ? background_state->const_array(mfi) : Array4<const Real>{};

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const Real pbase = anelastic_ref ? base(i,j,k,ReferenceProfile::pbase_comp) : Real(0);
            if (anelastic_ref) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(Math::isfinite(pbase) && pbase > Real(0),
                                                 "BaseDensityWeighted SDM requires finite positive base pressure");
            }
            const auto air_state = state_from_rho_theta(
                cons_state_arr(i,j,k,ConsDensity_comp), cons_state_arr(i,j,k,RhoPotTemp_comp), vapor_arr(i,j,k,0),
                rdOverCp, anelastic_ref, pbase);
            if (anelastic_ref) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    Math::isfinite(vapor_arr(i,j,k,0)) &&
                    Math::isfinite(air_state.temperature) && air_state.temperature > Real(0),
                    "BaseDensityWeighted SDM requires finite vap_transfer and positive finite temperature");
            }
            tstar_view(i,j,k,0) = air_state.temperature;
            scalar_view_arr(i,j,k,0) = air_state.pressure_pascal;
        });
    }

    AMREX_ASSERT( !m_mic_fabs[lev][MicVar_Droplet::pressure]->contains_nan() );
    AMREX_ASSERT( !m_mic_fabs[lev][MicVar_Droplet::temperature]->contains_nan() );

    {
        auto& vapor_species_mat = m_droplet_container->lookupSpeciesMaterial(Substance::Name::H2O);

        vapor_species_mat.fillVaporFraction( (*m_mic_fabs[lev][MicVar_Droplet::water_sat]),
                                             (*m_mic_fabs[lev][MicVar_Droplet::temperature]),
                                             (*m_mic_fabs[lev][MicVar_Droplet::pressure]) );

        for (   MFIter mfi(*m_mic_fabs[lev][MicVar_Droplet::water_sat]); mfi.isValid();
                ++mfi ) {

            Box bx = mfi.tilebox();
            bx.grow( m_mic_fabs[lev][MicVar_Droplet::water_sat]->nGrowVect() );

            const Array4<Real>& snow_frac_arr = m_mic_fabs[lev][MicVar_Droplet::water_sat]->array(mfi);
            const Array4<Real const>& vapor_arr = m_mic_fabs[lev][MicVar_Droplet::q_v]->const_array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            { snow_frac_arr(i,j,k,0) = vapor_arr(i,j,k,0) / snow_frac_arr(i,j,k,0); });

        }
    }

    if (m_with_cold_phase) {
        auto& ice_species_mat = m_droplet_container->lookupSpeciesMaterial(Substance::Name::ice);

        ice_species_mat.fillVaporFraction( (*m_mic_fabs[lev][MicVar_Droplet::ice_sat]),
                                             (*m_mic_fabs[lev][MicVar_Droplet::temperature]),
                                             (*m_mic_fabs[lev][MicVar_Droplet::pressure]) );

        for (   MFIter mfi(*m_mic_fabs[lev][MicVar_Droplet::ice_sat]); mfi.isValid();
                ++mfi ) {

            Box bx = mfi.tilebox();
            bx.grow( m_mic_fabs[lev][MicVar_Droplet::ice_sat]->nGrowVect() );

            const Array4<Real>& snow_frac_arr = m_mic_fabs[lev][MicVar_Droplet::ice_sat]->array(mfi);
            const Array4<Real const>& vapor_arr = m_mic_fabs[lev][MicVar_Droplet::q_v]->const_array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            { snow_frac_arr(i,j,k,0) = (snow_frac_arr(i,j,k,0) > Real(0) ? vapor_arr(i,j,k,0) / snow_frac_arr(i,j,k,0) : Real(0)); });

        }
    }

    for (int is = m_kind_start; is < m_num_kinds; is++) {
        auto& sp_species_mat = m_droplet_container->lookupSpeciesMaterial(m_kinds[is]);
        sp_species_mat.fillVaporFraction((*m_mic_fabs[lev][s_sat_slot(is,m_kind_start)]),
                                            (*m_mic_fabs[lev][MicVar_Droplet::temperature]),
                                            (*m_mic_fabs[lev][MicVar_Droplet::pressure]) );
        for (   MFIter mfi(*m_mic_fabs[lev][s_sat_slot(is,m_kind_start)]); mfi.isValid();
                ++mfi ) {

            Box bx = mfi.tilebox();
            bx.grow( m_mic_fabs[lev][s_sat_slot(is,m_kind_start)]->nGrowVect() );

            const Array4<Real>& snow_frac_arr = m_mic_fabs[lev][s_sat_slot(is,m_kind_start)]->array(mfi);
            const Array4<Real const>& vapor_arr = m_mic_fabs[lev][s_vapor_slot(is,m_kind_start)]->const_array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            { snow_frac_arr(i,j,k,0) = vapor_arr(i,j,k,0) / snow_frac_arr(i,j,k,0); });
        }
    }

    const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                         ? m_droplet_container->Geom(lev)
                         : m_geom;
    for (auto i(0); i < MicVar_Droplet::VarCount; i++) {
        m_mic_fabs[lev][i]->FillBoundary(geom.periodicity());
    }
}

void DropletMoist::Transfer_Micro_to_State (MultiFab& a_conserved)
{
    BL_PROFILE("DropletMoist::Copy_Micro_to_state()");

    const int lev = m_active_level;
    const auto& ghost_vec = a_conserved.nGrowVect();

    iMultiFab fine_mask = fineCoverMask(lev);

    for ( MFIter mfi(a_conserved); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(ghost_vec);

        auto cons_states_view = a_conserved.array(mfi);
        auto mask_arr = fine_mask.const_array(mfi);

        {
            auto pot_temp_arr = m_mic_fabs[lev][MicVar_Droplet::pottemp]->const_array(mfi);
            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (mask_arr(i,j,k) == 0) return;
                cons_states_view(i,j,k,RhoPotTemp_comp) = cons_states_view(i,j,k,ConsDensity_comp)*pot_temp_arr(i,j,k);
            });
        }

        {
            auto qvapor_view = m_mic_fabs[lev][MicVar_Droplet::q_v]->const_array(mfi);
            auto qcloud_view = m_mic_fabs[lev][MicVar_Droplet::q_c]->const_array(mfi);
            auto qrain_view = m_mic_fabs[lev][MicVar_Droplet::q_r]->const_array(mfi);
            auto qice_view = m_mic_fabs[lev][MicVar_Droplet::q_i]->const_array(mfi);
            auto qsnow_view = m_mic_fabs[lev][MicVar_Droplet::q_s]->const_array(mfi);
            auto qgraup_view = m_mic_fabs[lev][MicVar_Droplet::q_g]->const_array(mfi);

            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (mask_arr(i,j,k) == 0) return;
                cons_states_view(i,j,k,RhoMoist1_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qvapor_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist2_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qcloud_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist3_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qice_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist4_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qrain_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist5_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qsnow_view(i,j,k);
                cons_states_view(i,j,k,RhoMoist6_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qgraup_view(i,j,k);
            });
        }

        for (int is = m_kind_start; is < m_num_kinds; is++) {
            auto qvapor_view = m_mic_fabs[lev][s_vapor_slot(is,m_kind_start)]->array(mfi);
            auto qcloud_view = m_mic_fabs[lev][s_cloud_slot(is,m_kind_start)]->array(mfi);
            auto vap_comp_index = q_vapor_slot(is,m_kind_start);
            auto cloud_water_comp = q_cloud_slot(is,m_kind_start);
            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (mask_arr(i,j,k) == 0) return;
                cons_states_view(i,j,k,vap_comp_index) = cons_states_view(i,j,k,ConsDensity_comp)*qvapor_view(i,j,k);
                cons_states_view(i,j,k,cloud_water_comp) = cons_states_view(i,j,k,ConsDensity_comp)*qcloud_view(i,j,k);
            });
        }
    }

    const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                         ? m_droplet_container->Geom(lev)
                         : m_geom;
    a_conserved.FillBoundary(geom.periodicity());
}

void DropletMoist::Refresh_Micro_Vars (MultiFab& a_conserved)
{
    BL_PROFILE("DropletMoist::Refresh_Micro_Vars()");
    Import_State_to_Micro(a_conserved);
}

void DropletMoist::Refresh_Micro_Vars (MultiFab& a_conserved,
                                           const MultiFab* background_state)
{
    Import_State_to_Micro(a_conserved, background_state);
}

void DropletMoist::CoarsenMicroFields (const int finest_level)
{
    BL_PROFILE("DropletMoist::CoarsenMicroFields()");

    for (int lev = finest_level; lev >= 1; --lev) {
        if (lev >= static_cast<int>(m_mic_fabs.size())) continue;
        if (m_mic_fabs[lev].empty() || m_mic_fabs[lev-1].empty()) continue;

        const IntVect rr = refRatioUnder(lev);

        const int n = std::min<int>(static_cast<int>(m_mic_fabs[lev].size()),
                                    static_cast<int>(m_mic_fabs[lev-1].size()));

        std::vector<Real> bottom_scale(n, Real(0));
        const Real recip_area = Real(1) / static_cast<Real>(rr[0] * rr[1]);
        for (int v : {int(MicVar_Droplet::rain_precip_sum), int(MicVar_Droplet::graupel_precip_sum),
                      int(MicVar_Droplet::snow_precip_sum), int(MicVar_Droplet::total_precip_sum)}) {
            bottom_scale[v] = recip_area;
        }
        for (int v : bottomMassAccumIdx()) {
            if (v < n) { bottom_scale[v] = Real(1); }
        }
        std::unique_ptr<GroundLayerRestrict> ground;

        for (int v = 0; v < n; ++v) {
            if (!m_mic_fabs[lev][v] || !m_mic_fabs[lev-1][v]) continue;
            if (bottom_scale[v] > Real(0)) {
                if (!ground) {
                    ground = std::make_unique<GroundLayerRestrict>(
                        m_mic_fabs[lev][v]->boxArray(), m_mic_fabs[lev][v]->DistributionMap(),
                        rr, bottomK(lev), bottomK(lev-1));
                }
                ground->apply(*m_mic_fabs[lev][v], *m_mic_fabs[lev-1][v], bottom_scale[v]);
                continue;
            }
            average_down( *m_mic_fabs[lev][v],
                          *m_mic_fabs[lev-1][v],
                          0,
                          m_mic_fabs[lev][v]->nComp(),
                          rr );
        }
    }
}

void DropletMoist::Refresh_Cons_Fields (MultiFab& a_conserved, const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::Refresh_Cons_Fields()");
    fillCloudRainWater(a_nodal_z_coords);
    fillFrozenWater(a_nodal_z_coords);
    fillTotalWater();
    accumulateRainfall(a_nodal_z_coords);
    accumulateSnowfall(a_nodal_z_coords);

    fillCloudSpecies(a_nodal_z_coords);
    fillTotalSpecies();
    accumulateSpecies(a_nodal_z_coords);
    accrueAerosolMass(a_nodal_z_coords);

    if (!m_no_feedback) { Transfer_Micro_to_State(a_conserved); }
}

void DropletMoist::Refresh_Diagnostic_Fields (MultiFab& cons, const MultiFab& z)
{
    if (m_no_feedback || m_nonmoist_state_count == 0) { return; }
    const int lev = m_active_level;
    AllocateMicFields(lev, cons);
    auto& rho = *m_mic_fabs[lev][MicVar_Droplet::rho];
    const auto& geom = m_droplet_container->Geom(lev);
    for (MFIter mfi(rho); mfi.isValid(); ++mfi) {
        const auto s = cons.const_array(mfi);
        const auto r = rho.array(mfi);
        const Box valid = mfi.validbox();
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const IntVect cell = amrex::min(amrex::max(IntVect(i,j,k), valid.smallEnd()),
                                           valid.bigEnd());
            r(i,j,k) = s(cell, ConsDensity_comp);
        });
    }
    rho.FillBoundary(geom.periodicity());
    for (int is = m_kind_start; is < m_num_kinds; ++is) {
        auto& qc = *m_mic_fabs[lev][s_cloud_slot(is,m_kind_start)];
        auto& qv = *m_mic_fabs[lev][s_vapor_slot(is,m_kind_start)];
        const int cloud_water_comp = q_cloud_slot(is,m_kind_start);
        const int vap_comp_index = q_vapor_slot(is,m_kind_start);
        for (MFIter mfi(qv); mfi.isValid(); ++mfi) {
            const auto s = cons.const_array(mfi);
            const auto v = qv.array(mfi);
            const Box valid = mfi.validbox();
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const IntVect cell = amrex::min(amrex::max(IntVect(i,j,k), valid.smallEnd()),
                                               valid.bigEnd());
                v(i,j,k) = s(cell, vap_comp_index) / s(cell, ConsDensity_comp);
            });
        }
        qv.FillBoundary(geom.periodicity());
        fillCloudSpecies(is, z);
        fillTotalSpecies(is);
        for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
            const auto s = cons.array(mfi);
            const auto c = qc.const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                s(i,j,k,cloud_water_comp) = c(i,j,k) * s(i,j,k,ConsDensity_comp);
            });
        }
    }
}

void DropletMoist::toMixingRatio (MultiFab& a_density_mf,
                                         const int a_comp)
{
    BL_PROFILE("DropletMoist::toMixingRatio()");

    const int lev = m_active_level;
    const auto& ghost_vec = a_density_mf.nGrowVect();

    for ( MFIter mfi(a_density_mf); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(ghost_vec);

        auto rho_fab_view = m_mic_fabs[lev][MicVar_Droplet::rho]->const_array(mfi);
        auto patch_arr = a_density_mf.array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        { patch_arr(i,j,k,a_comp) /= rho_fab_view(i,j,k); });
    }

    const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                         ? m_droplet_container->Geom(lev)
                         : m_geom;
    a_density_mf.FillBoundary(geom.periodicity());
}

void DropletMoist::scaleByDensity (MultiFab& a_density_mf,
                                         const int a_comp)
{
    BL_PROFILE("DropletMoist::scaleByDensity()");

    const int lev = m_active_level;
    const auto& ghost_vec = a_density_mf.nGrowVect();

    for ( MFIter mfi(a_density_mf); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(ghost_vec);

        auto rho_fab_view = m_mic_fabs[lev][MicVar_Droplet::rho]->const_array(mfi);
        auto patch_arr = a_density_mf.array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        { patch_arr(i,j,k,a_comp) *= rho_fab_view(i,j,k); });
    }

    const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                         ? m_droplet_container->Geom(lev)
                         : m_geom;
    a_density_mf.FillBoundary(geom.periodicity());
}

void DropletMoist::fillCloudRainWater (const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::fillCloudRainWater()");

    const int lev = m_active_level;

    m_droplet_container->radiusBandDensity( *(m_mic_fabs[lev][MicVar_Droplet::q_c]),
                                        a_nodal_z_coords,
                                        lev,
                                        0,
                                        m_rain_radius );
    m_droplet_container->radiusBandDensity( *(m_mic_fabs[lev][MicVar_Droplet::q_r]),
                                        a_nodal_z_coords,
                                        lev,
                                        m_rain_radius,
                                        one );

    if (m_sim_dim == DropletSimulationDim::column_z) {
        for ( MFIter mfi(*m_mic_fabs[lev][MicVar_Droplet::q_c]); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            int imin = bx.smallEnd(0);
            int jmin = bx.smallEnd(1);
            auto qcloud_view = m_mic_fabs[lev][MicVar_Droplet::q_c]->array(mfi);
            auto qrain_view = m_mic_fabs[lev][MicVar_Droplet::q_r]->array(mfi);

            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                qcloud_view(i,j,k) = qcloud_view(imin,jmin,k);
                qrain_view(i,j,k) = qrain_view(imin,jmin,k);
            });
        }
    }

    toMixingRatio(*(m_mic_fabs[lev][MicVar_Droplet::q_c]));
    toMixingRatio(*(m_mic_fabs[lev][MicVar_Droplet::q_r]));
}

void DropletMoist::fillFrozenWater (const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::fillFrozenWater()");

    const int lev = m_active_level;

    if (m_with_cold_phase) {
        m_droplet_container->pristineIceDensity ( *(m_mic_fabs[lev][MicVar_Droplet::q_i]), a_nodal_z_coords, lev, m_rime_mass_ratio );
        m_droplet_container->aggregateIceDensity ( *(m_mic_fabs[lev][MicVar_Droplet::q_s]), a_nodal_z_coords, lev, m_rime_mass_ratio );
        m_droplet_container->heavilyRimedIceDensity ( *(m_mic_fabs[lev][MicVar_Droplet::q_g]), a_nodal_z_coords, lev, m_rime_mass_ratio );

        if (m_sim_dim == DropletSimulationDim::column_z) {
            for ( MFIter mfi(*m_mic_fabs[lev][MicVar_Droplet::q_c]); mfi.isValid(); ++mfi) {
                Box bx = mfi.tilebox();
                int imin = bx.smallEnd(0);
                int jmin = bx.smallEnd(1);
                auto qice_view = m_mic_fabs[lev][MicVar_Droplet::q_i]->array(mfi);
                auto qgraup_view = m_mic_fabs[lev][MicVar_Droplet::q_g]->array(mfi);
                auto qsnow_view = m_mic_fabs[lev][MicVar_Droplet::q_s]->array(mfi);

                ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    qice_view(i,j,k) = qice_view(imin,jmin,k);
                    qgraup_view(i,j,k) = qgraup_view(imin,jmin,k);
                    qsnow_view(i,j,k) = qsnow_view(imin,jmin,k);
                });
            }
        }

        toMixingRatio(*(m_mic_fabs[lev][MicVar_Droplet::q_i]));
        toMixingRatio(*(m_mic_fabs[lev][MicVar_Droplet::q_g]));
        toMixingRatio(*(m_mic_fabs[lev][MicVar_Droplet::q_s]));
    }
}

void DropletMoist::fillTotalWater ()
{
    BL_PROFILE("DropletMoist::fillTotalWater()");

    const int lev = m_active_level;

    for ( MFIter mfi(*m_mic_fabs[lev][MicVar_Droplet::q_t]); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(m_mic_fabs[lev][MicVar_Droplet::q_t]->nGrowVect());

        auto qvapor_view = m_mic_fabs[lev][MicVar_Droplet::q_v]->const_array(mfi);
        auto qcloud_view = m_mic_fabs[lev][MicVar_Droplet::q_c]->const_array(mfi);
        auto qrain_view = m_mic_fabs[lev][MicVar_Droplet::q_r]->const_array(mfi);
        auto qice_view = m_mic_fabs[lev][MicVar_Droplet::q_i]->const_array(mfi);
        auto qsnow_view = m_mic_fabs[lev][MicVar_Droplet::q_s]->const_array(mfi);
        auto qgraup_view = m_mic_fabs[lev][MicVar_Droplet::q_g]->const_array(mfi);
        auto qtotal_view = m_mic_fabs[lev][MicVar_Droplet::q_t]->array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            qtotal_view(i,j,k) = qvapor_view(i,j,k) + qcloud_view(i,j,k)
                             + qrain_view(i,j,k)
                             + qice_view(i,j,k)
                             + qsnow_view(i,j,k)
                             + qgraup_view(i,j,k);
        });
    }
}

void DropletMoist::accumulateRainfall (const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::accumulateRainfall()");

    const int lev = m_active_level;
    const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                         ? m_droplet_container->Geom(lev)
                         : m_geom;
    auto domain = geom.Domain();
    int zbox_lo = domain.smallEnd(2);
    auto dt = m_time_step;

    auto& vapor_species_mat = m_droplet_container->lookupSpeciesMaterial(Substance::Name::H2O);
    auto species_density = vapor_species_mat.m_mass_density;

    MultiFab mf_vert_flux( m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]->boxArray(),
                       m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]->DistributionMap(),
                       1,
                       m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]->nGrowVect() );
    m_droplet_container->speciesPartialFlux(mf_vert_flux, a_nodal_z_coords, lev, m_water_slot, 2);

    for ( MFIter mfi((*m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]),TilingIfNotGPU());
          mfi.isValid(); ++mfi ) {
        Box bx = mfi.tilebox();
        const Array4<Real const>& zflux_view = mf_vert_flux.const_array(mfi);
        const Array4<Real>& rain_acc_view = m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]->array(mfi);
        const Array4<Real>& precip_total_arr = m_mic_fabs[lev][MicVar_Droplet::total_precip_sum]->array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (k == zbox_lo) {
                auto rain_precip_sum = std::max(Real(0), -zflux_view(i,j,k)*dt/species_density);
                rain_acc_view(i,j,k) += (rain_precip_sum * Real(1000.0)  );
                precip_total_arr(i,j,k) += (rain_precip_sum * Real(1000.0)  );
            }
        });
    }
}

void DropletMoist::accumulateSnowfall (const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::accumulateSnowfall()");

    const int lev = m_active_level;

    if (m_with_cold_phase) {
        const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                             ? m_droplet_container->Geom(lev)
                             : m_geom;
        auto domain = geom.Domain();
        int zbox_lo = domain.smallEnd(2);
        auto dt = m_time_step;

        auto& vapor_species_mat = m_droplet_container->lookupSpeciesMaterial(Substance::Name::ice);
        auto species_density = vapor_species_mat.m_mass_density;
        const Real h2o_density_val = m_droplet_container->lookupSpeciesMaterial(Substance::Name::H2O).m_mass_density;

        MultiFab mf_vert_flux( m_mic_fabs[lev][MicVar_Droplet::snow_precip_sum]->boxArray(),
                           m_mic_fabs[lev][MicVar_Droplet::snow_precip_sum]->DistributionMap(),
                           1,
                           m_mic_fabs[lev][MicVar_Droplet::snow_precip_sum]->nGrowVect() );
        m_droplet_container->speciesPartialFlux(mf_vert_flux, a_nodal_z_coords, lev, m_ice_slot, 2);

        for ( MFIter mfi((*m_mic_fabs[lev][MicVar_Droplet::snow_precip_sum]),TilingIfNotGPU()); mfi.isValid(); ++mfi ) {
            Box bx = mfi.tilebox();
            const Array4<Real const>& zflux_view = mf_vert_flux.const_array(mfi);
            const Array4<Real>& snow_total_arr = m_mic_fabs[lev][MicVar_Droplet::snow_precip_sum]->array(mfi);
            const Array4<Real>& precip_total_arr = m_mic_fabs[lev][MicVar_Droplet::total_precip_sum]->array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (k == zbox_lo) {
                    auto snow_precip_sum = std::max(Real(0), -zflux_view(i,j,k)*dt/species_density);
                    snow_total_arr(i,j,k) += (snow_precip_sum * Real(1000)  );
                    auto ice_water_equiv = std::max(Real(0), -zflux_view(i,j,k)*dt/h2o_density_val);
                    precip_total_arr(i,j,k) += (ice_water_equiv * Real(1000)  );
                }
            });
        }
    }
}

void DropletMoist::fillCloudSpecies (const int a_i, const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::fillCloudSpecies()");

    const int lev = m_active_level;

    m_droplet_container->speciesPartialDensity( *(m_mic_fabs[lev][s_cloud_slot(a_i,m_kind_start)]),
                                          a_nodal_z_coords,
                                          lev,
                                          a_i );
    if (m_sim_dim == DropletSimulationDim::column_z) {
        for ( MFIter mfi(*m_mic_fabs[lev][s_cloud_slot(a_i,m_kind_start)]); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            int imin = bx.smallEnd(0);
            int jmin = bx.smallEnd(1);
            auto qcloud_view = m_mic_fabs[lev][s_cloud_slot(a_i,m_kind_start)]->array(mfi);

            ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            { qcloud_view(i,j,k) = qcloud_view(imin,jmin,k); });
        }
    }
    toMixingRatio(*(m_mic_fabs[lev][s_cloud_slot(a_i,m_kind_start)]));
}

void DropletMoist::fillTotalSpecies (const int a_i)
{
    BL_PROFILE("DropletMoist::fillTotalSpecies()");

    const int lev = m_active_level;

    for ( MFIter mfi(*m_mic_fabs[lev][s_total_slot(a_i,m_kind_start)]); mfi.isValid(); ++mfi) {

        Box bx = mfi.tilebox();
        bx.grow(m_mic_fabs[lev][MicVar_Droplet::q_t]->nGrowVect());

        auto qcloud_view = m_mic_fabs[lev][s_cloud_slot(a_i,m_kind_start)]->const_array(mfi);
        auto qvapor_view = m_mic_fabs[lev][s_vapor_slot(a_i,m_kind_start)]->const_array(mfi);
        auto qtotal_view = m_mic_fabs[lev][s_total_slot(a_i,m_kind_start)]->array(mfi);

        ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        { qtotal_view(i,j,k) = qvapor_view(i,j,k) + qcloud_view(i,j,k); });
    }
}

void DropletMoist::accumulateSpecies (const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::accumulateSpecies()");

    const int lev = m_active_level;
    const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                         ? m_droplet_container->Geom(lev)
                         : m_geom;
    auto domain = geom.Domain();
    const auto dx = CellSpacingArray(geom);
    int zbox_lo = domain.smallEnd(2);
    auto dt = m_time_step;

    for (int is = m_kind_start; is < m_num_kinds; is++) {
        MultiFab mf_vert_flux( m_mic_fabs[lev][s_sat_slot(is,m_kind_start)]->boxArray(),
                           m_mic_fabs[lev][s_sat_slot(is,m_kind_start)]->DistributionMap(),
                           1,
                           m_mic_fabs[lev][s_sat_slot(is,m_kind_start)]->nGrowVect() );
        m_droplet_container->speciesPartialFlux(mf_vert_flux, a_nodal_z_coords, lev, is, 2);

        for ( MFIter mfi((*m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]),TilingIfNotGPU());
              mfi.isValid(); ++mfi ) {
            Box bx = mfi.tilebox();
            const Array4<Real const>& zflux_view = mf_vert_flux.const_array(mfi);
            const Array4<Real>& accrued_arr = m_mic_fabs[lev][s_accum_slot(is,m_kind_start)]->array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (k == zbox_lo) {
                    auto accum = std::max(Real(0), -zflux_view(i,j,k)*dt*dx[0]*dx[1]);
                    accrued_arr(i,j,k) += accum;
                }
            });
        }
    }
}

void DropletMoist::accrueAerosolMass (const MultiFab& a_nodal_z_coords)
{
    BL_PROFILE("DropletMoist::accrueAerosolMass()");

    const int lev = m_active_level;
    const Geometry& geom = (m_droplet_container && lev < m_droplet_container->numLevels())
                         ? m_droplet_container->Geom(lev)
                         : m_geom;
    auto domain = geom.Domain();
    const auto dx = CellSpacingArray(geom);
    int zbox_lo = domain.smallEnd(2);
    auto dt = m_time_step;

    for (int ia = 0; ia < m_num_aerosol_kinds; ia++) {
        MultiFab mf_vert_flux( m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]->boxArray(),
                           m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]->DistributionMap(),
                           1,
                           m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]->nGrowVect() );
        m_droplet_container->aerosolPartialFlux(mf_vert_flux, a_nodal_z_coords, lev, ia, 2);

        for ( MFIter mfi((*m_mic_fabs[lev][MicVar_Droplet::rain_precip_sum]),TilingIfNotGPU());
              mfi.isValid(); ++mfi ) {
            Box bx = mfi.tilebox();
            const Array4<Real const>& zflux_view = mf_vert_flux.const_array(mfi);
            const Array4<Real>& accrued_arr = m_mic_fabs[lev][aerosol_accum_slot(m_num_nonmoist_kinds,ia)]->array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (k == zbox_lo) {
                    auto accum = std::max(Real(0), -zflux_view(i,j,k)*dt*dx[0]*dx[1]);
                    accrued_arr(i,j,k) += accum;
                }
            });
        }
    }
}

