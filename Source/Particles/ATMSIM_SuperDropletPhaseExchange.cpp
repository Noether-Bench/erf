#include "ATMSIM_CloudDropPC.H"
#include "AtmSim_StateData.H"
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuBuffer.H>
#include <AMReX_TracerParticle_mod_K.H>
#include "AtmSim_NumConst.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_SuperDropletPhaseExchange.H"
#include "ATMSIM_InterpolationUtils.H"
#include "ATMSIM_SaturationUtils.H"


using namespace amrex;
using namespace CloudDropPCDefn;

AMREX_ENUM(InterpSlotLV, sat_pressure, sat_frac_val, temperature, pressure, FIELD_COUNT);

AMREX_ENUM(InterpSlotSL, temperature, sat_frac_val, air_density, FIELD_COUNT);

AMREX_ENUM(InterpSlotSV, sat_pressure, e_sat_ratio_ice, sat_frac_val, density, temperature, pressure, air_density, FIELD_COUNT);

void CloudDropPC::PhaseExchange_LV (  int                                         a_lev,
                                      double                                      a_step_size,
                                      const Substance::Name&                        a_vapor_species,
                                      const MultiFab&                             a_temp_mf,
                                      const MultiFab&                             a_press_mf,
                                      const MultiFab&                             a_sat_vap_press,
                                      const MultiFab&                             a_rel_humidity,
                                      const Vector<std::unique_ptr<MultiFab>>&    a_nodal_z_coords,
                                      const bool                                  a_is_liquid )
{
    using namespace LiquidVaporTransfer;

    BL_PROFILE("CloudDropPC::PhaseExchange_LV()");

    const auto process_context = assembleProcessContext(a_lev);

    const std::unique_ptr<MultiFab>& phys_z_nodes = a_nodal_z_coords[a_lev];

    int vapor_idx = -1;
    Real species_density = -1;
    for (int i = 0; i < m_num_kinds; i++) {
        if (m_species_material[i]->m_name == a_vapor_species) {
            vapor_idx = i;
            species_density = m_species_material[i]->m_mass_density;
        }
    }
    AMREX_ALWAYS_ASSERT(vapor_idx >= 0);
    AMREX_ALWAYS_ASSERT(species_density >= 0);
    const SubstanceMaterial vapor_species_mat(*(m_species_material[vapor_idx]));
    const SubstanceMaterialCore& vapor_props_core = vapor_species_mat;

    const bool log_failed_steps = m_report_unconverged;
    [[maybe_unused]] FILE* log_stream = m_mass_change_output_file.get();
    auto cfl = m_mass_change_courant_limit;
    auto ti_method_sel = m_mass_change_integrator;

    const bool vent_enabled = m_ventilation_enabled && a_is_liquid;
    const auto vent_fit_a1 = static_cast<ParticleReal>(m_ventilation_alpha1);
    const auto vent_fit_b1  = static_cast<ParticleReal>(m_ventilation_beta1);
    const auto vent_fit_a2 = static_cast<ParticleReal>(m_ventilation_alpha2);
    const auto vent_fit_b2  = static_cast<ParticleReal>(m_ventilation_beta2);
    const auto vent_fit_cap   = static_cast<ParticleReal>(m_ventilation_cap);

    radiusSqRate<ParticleReal> radius_sq_rate{ static_cast<ParticleReal>(vapor_species_mat.m_vaporization_heat),
                                 static_cast<ParticleReal>(therm_cond_const),
                                 static_cast<ParticleReal>(vapor_species_mat.m_vapor_gas_const),
                                 static_cast<ParticleReal>(species_density) };

    IterativeRootSolver< radiusSqRate<ParticleReal>, ParticleReal > newton_root_finder{ radius_sq_rate,
                                                                      static_cast<ParticleReal>(m_newton_relative_tolerance),
                                                                      static_cast<ParticleReal>(m_newton_absolute_tolerance),
                                                                      static_cast<ParticleReal>(m_newton_step_tolerance),
                                                                      m_newton_max_iterations };


    visitParticleTiles(a_lev, process_context,
        [&](ParIterType& pti, int grid, ParticleType* p_pbox,
            const DropletProcess::ParticleFieldPtrs& ptrs,
            const DropletProcess::ProcessSetup& ctx)
    {
        amrex::ignore_unused(pti);
        auto zheight_fn = (*phys_z_nodes)[grid].array();


        const auto& sat_vap_press_arr = a_sat_vap_press[grid].array();
        const auto& rel_humidity_arr = a_rel_humidity[grid].array();
        const auto& temp_fab_view = a_temp_mf[grid].array();
        const auto& press_arr = a_press_mf[grid].array();

        Gpu::Buffer<Long> failed_step_count({0});
        auto* failed_step_count_ptr = failed_step_count.data();

        AMREX_ASSERT_WITH_MESSAGE( ti_method_sel == DropMassStepScheme::RK4 ||
                                   ti_method_sel == DropMassStepScheme::EMBEDDED3 ||
                                   ti_method_sel == DropMassStepScheme::BE ||
                                   ti_method_sel == DropMassStepScheme::CN ||
                                   ti_method_sel == DropMassStepScheme::IMPLICIT2,
                                   "ERROR: invalid time integrator choice!" );

        ParallelFor(ptrs.num_particles, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }
            if (ptrs.live_tag_ptr[i] == 0) { return; }

            auto droplet_phase = drop_phase(i, ctx.water_idx, ctx.ice_idx, ptrs.species_mass_ptrs);
            if (a_is_liquid && (droplet_phase != DropletPhase::water)) { return; }

            if (ATMSIM::Interpolation::stencilBeyondZ(p, ctx.plo, ctx.dxi, zheight_fn)) { return; }

            constexpr int nf = static_cast<int>(InterpSlotLV::FIELD_COUNT);
            ParticleReal fv[nf];
            const Array4<const Real> fa[nf] = {
                sat_vap_press_arr, rel_humidity_arr, temp_fab_view, press_arr
            };
            ATMSIM::Interpolation::sampleFields(
                p, ctx.plo, ctx.dxi, fa, fv, nf
            );
            const auto sat_pressure       = fv[static_cast<int>(InterpSlotLV::sat_pressure)];
            const auto sat_frac_val   = fv[static_cast<int>(InterpSlotLV::sat_frac_val)];
            const auto temperature = fv[static_cast<int>(InterpSlotLV::temperature)];
            const auto pressure    = fv[static_cast<int>(InterpSlotLV::pressure)];

            ParticleReal solute_amount = zero;
            if (a_is_liquid) {
                for (int j = 0; j < ctx.n_species; j++) {
                    if (j != vapor_idx) {
                        solute_amount += (ptrs.species_mass_ptrs[j][i]*ptrs.species_ion_arr[j]/ptrs.species_mw_arr[j]);
                    }
                }
                for (int j = 0; j < ctx.num_aerosol_kinds; j++) {
                    solute_amount += (ptrs.aerosol_mass_ptrs[j][i]*ptrs.aerosol_ion_arr[j]/ptrs.aerosol_mw_arr[j]);
                }
            }

            auto coeff_kelvin = vapor_props_core.kelvinCurvature(static_cast<Real>(temperature));
            auto coeff_solute = vapor_props_core.soluteVolumeTerm();
            auto molecular_diffusivity = vapor_props_core.molecularDiffusivity(static_cast<Real>(temperature), static_cast<Real>(pressure));


            TI< radiusSqRate<ParticleReal>,
                IterativeRootSolver<radiusSqRate<ParticleReal>, ParticleReal>,
                ParticleReal > ti { radius_sq_rate, newton_root_finder, static_cast<ParticleReal>(a_step_size), 100,
                                    sat_frac_val, temperature, sat_pressure,
                                    static_cast<ParticleReal>(molecular_diffusivity),
                                    static_cast<ParticleReal>(coeff_kelvin),
                                    static_cast<ParticleReal>(coeff_solute),
                                    solute_amount,
                                    static_cast<ParticleReal>(cfl),
                                    ParticleReal(1e-40), ParticleReal(1e-3), ParticleReal(1e-6),
                                    false, false,
                                    vent_enabled,
                                    vent_fit_a1, vent_fit_b1,
                                    vent_fit_a2, vent_fit_b2,
                                    vent_fit_cap };

            auto radius_init = drop_eff_radius( i, ctx.water_idx,
                                               ctx.liquid_rho_val,
                                               ctx.n_species, ctx.num_aerosol_kinds,
                                               ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                                               ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs,
                                               ptrs.species_density_arr, ptrs.aerosol_density_arr );

            auto drop_rad_sq = radius_init*radius_init;
            bool success = false;
            if (ti_method_sel == DropMassStepScheme::RK4) {
                ti.rk4(drop_rad_sq, success);
            } else if (ti_method_sel == DropMassStepScheme::EMBEDDED3) {
                ti.embeddedRk3(drop_rad_sq, success);
            } else if (ti_method_sel == DropMassStepScheme::BE) {
                ti.be(drop_rad_sq, success);
            } else if (ti_method_sel == DropMassStepScheme::CN) {
                ti.cn(drop_rad_sq, success);
            } else if (ti_method_sel == DropMassStepScheme::IMPLICIT2) {
                ti.implicitRk2(drop_rad_sq, success);
            }

            if (!success) {
                if (log_failed_steps) {
#ifndef AMREX_USE_GPU
                    fprintf(log_stream,
                            "r=%1.16e, S=%1.16e, T=%1.16e, e=%1.16e, sol_mass=%1.16e\n",
                            ptrs.radius_field_ptr[i], sat_frac_val, temperature, sat_pressure, solute_amount );
#endif
                }
                Gpu::Atomic::Add(failed_step_count_ptr, Long(1));
            } else {
                auto r_new = std::sqrt(drop_rad_sq);
                auto delta_mass = sphere_volume_factor*species_density * (r_new*r_new*r_new - radius_init*radius_init*radius_init);
                ptrs.species_mass_ptrs[vapor_idx][i] += delta_mass;
                ptrs.species_mass_ptrs[vapor_idx][i] = std::max(ptrs.species_mass_ptrs[vapor_idx][i],ParticleReal(0));

                CloudDropPC::refreshDropAttributes(
                    i, ptrs.radius_field_ptr, ptrs.particle_mass_ptr, ctx.water_idx, ctx.liquid_rho_val,
                    ctx.n_species, ctx.num_aerosol_kinds, ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                    ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs, ptrs.species_density_arr, ptrs.aerosol_density_arr);
            }

        });
        Gpu::synchronize();
#ifdef AMREX_USE_OMP
#pragma omp atomic
#endif
        m_num_nonconverged_drops += static_cast<long>(*(failed_step_count.copyToHost()));
    });

}

void CloudDropPC::PhaseExchange_SL (  int                                         a_lev,
                                      double                                      a_step_size,
                                      const MultiFab&                             a_temp_mf,
                                      const MultiFab&                             a_rel_humidity,
                                      const MultiFab&                             a_air_density_mf,
                                      const Vector<std::unique_ptr<MultiFab>>&    a_nodal_z_coords )
{
    BL_PROFILE("CloudDropPC::PhaseExchange_SL()");
    AMREX_ASSERT(a_lev >= 0 && a_lev <= finestLevel());

    if (m_ice_slot < 0) { return; }

    const auto process_context = assembleProcessContext(a_lev);

    const std::unique_ptr<MultiFab>& phys_z_nodes = a_nodal_z_coords[a_lev];

    AMREX_ALWAYS_ASSERT((process_context.water_idx >= 0) && (process_context.ice_idx >= 0) && (process_context.water_idx != process_context.ice_idx));

    const SubstanceMaterial water_species_mat(*(m_species_material[m_water_slot]));
    const SubstanceMaterialCore& water_props_core = water_species_mat;
    const ParticleReal melt_latent_heat = static_cast<ParticleReal>(water_props_core.m_fusion_heat);
    const ParticleReal melt_diff   = static_cast<ParticleReal>(vapor_diffusion_coeff);
    const ParticleReal e_sat_liquid_melt = static_cast<ParticleReal>(atmsim_satvp_water(static_cast<Real>(melt_temp), SolverSettings::saturation_scheme)*Real(100));
    DropMassExchange_SV::massRate<ParticleReal> melt_model{ static_cast<ParticleReal>(water_props_core.m_vaporization_heat),
                                                    static_cast<ParticleReal>(therm_cond_const),
                                                    static_cast<ParticleReal>(water_props_core.m_vapor_gas_const),
                                                    static_cast<ParticleReal>(water_props_core.m_mass_density) };
    const ParticleReal ice_mass_cutoff = static_cast<ParticleReal>(3.8403e-24);

    visitParticleTiles(a_lev, process_context,
        [&](ParIterType&  , int grid, ParticleType* p_pbox,
            const DropletProcess::ParticleFieldPtrs& ptrs,
            const DropletProcess::ProcessSetup& ctx)
    {
        auto zheight_fn = (*phys_z_nodes)[grid].array();

        const auto& rel_humidity_arr = a_rel_humidity[grid].array();
        const auto& temp_fab_view = a_temp_mf[grid].array();
        const auto& humid_rho_arr = a_air_density_mf[grid].array();

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor(ptrs.num_particles, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }
            if (ptrs.live_tag_ptr[i] == 0) { return; }

            if (ATMSIM::Interpolation::stencilBeyondZ(p, ctx.plo, ctx.dxi, zheight_fn)) { return; }

            constexpr int nf = static_cast<int>(InterpSlotSL::FIELD_COUNT);
            ParticleReal fv[nf];
            const Array4<const Real> fa[nf] = {
                temp_fab_view, rel_humidity_arr, humid_rho_arr
            };
            ATMSIM::Interpolation::sampleFields(
                p, ctx.plo, ctx.dxi, fa, fv, nf
            );
            const auto temperature = fv[static_cast<int>(InterpSlotSL::temperature)];
            const auto sat_frac_val   = fv[static_cast<int>(InterpSlotSL::sat_frac_val)];
            const auto air_density = fv[static_cast<int>(InterpSlotSL::air_density)];

            auto droplet_phase = drop_phase(i, ctx.water_idx, ctx.ice_idx, ptrs.species_mass_ptrs);
            if (droplet_phase == DropletPhase::water) {
                if ((temperature <= ptrs.freezing_temp_ptr[i]) && (sat_frac_val > one)) {
                    auto water_mass_pre = ptrs.species_mass_ptrs[ctx.water_idx][i];
                    if (water_mass_pre < ice_mass_cutoff) {
                        ptrs.species_mass_ptrs[ctx.water_idx][i] = zero;
                    } else {
                        ptrs.species_mass_ptrs[ctx.ice_idx][i] = water_mass_pre;
                        ptrs.species_mass_ptrs[ctx.water_idx][i] = zero;
                        ptrs.a_ptr[i] = ptrs.c_ptr[i] = std::cbrt(water_mass_pre/(sphere_volume_factor*ctx.ice_sp_density));
                        ptrs.rime_mass_ptr[i] = zero;
                        ptrs.monomer_count_ptr[i] = one;
                    }
                }

            } else {

                auto m_layer_ice   = ptrs.species_mass_ptrs[ctx.ice_idx][i];
                auto m_liquid_mass = ptrs.species_mass_ptrs[ctx.water_idx][i];

                if ((temperature > melt_temp) && (m_layer_ice > zero)) {

                    auto e_sat_liquid = static_cast<ParticleReal>(atmsim_satvp_water(static_cast<Real>(temperature), saturation_formula)*Real(100));
                    auto e_ambient = sat_frac_val * e_sat_liquid;
                    auto melt_flux = melt_model.meltingRate( ptrs.a_ptr[i], ptrs.c_ptr[i], ptrs.fall_speed_ptr[i],
                                                temperature, e_ambient, e_sat_liquid_melt,
                                                air_density, melt_diff, melt_latent_heat );

                    if (melt_flux < zero) {
                        auto dm = std::max(melt_flux*static_cast<ParticleReal>(a_step_size), -m_layer_ice);
                        auto ice_mass_next = m_layer_ice + dm;
                        if (ice_mass_next <= ice_mass_cutoff) {
                            ptrs.species_mass_ptrs[ctx.water_idx][i] = m_liquid_mass + m_layer_ice;
                            ptrs.species_mass_ptrs[ctx.ice_idx][i]   = zero;
                            ptrs.a_ptr[i] = ptrs.c_ptr[i] = ptrs.rime_mass_ptr[i] = zero;
                            ptrs.monomer_count_ptr[i] = zero;
                        } else {
                            auto frac  = ice_mass_next/m_layer_ice;
                            auto scale = std::cbrt(frac);
                            ptrs.a_ptr[i] *= scale;
                            ptrs.c_ptr[i] *= scale;
                            ptrs.rime_mass_ptr[i] *= frac;
                            ptrs.species_mass_ptrs[ctx.ice_idx][i]   = ice_mass_next;
                            ptrs.species_mass_ptrs[ctx.water_idx][i] = m_liquid_mass - dm;
                        }
                    }

                } else if ((temperature < melt_temp) && (m_liquid_mass > zero) && (m_layer_ice > zero)) {

                    auto ice_mass_next = m_layer_ice + m_liquid_mass;
                    auto scale = std::cbrt(ice_mass_next/m_layer_ice);
                    ptrs.a_ptr[i] *= scale;
                    ptrs.c_ptr[i] *= scale;
                    ptrs.species_mass_ptrs[ctx.ice_idx][i]   = ice_mass_next;
                    ptrs.species_mass_ptrs[ctx.water_idx][i] = zero;
                }
            }

            CloudDropPC::refreshDropAttributes(
                i, ptrs.radius_field_ptr, ptrs.particle_mass_ptr, ctx.water_idx, ctx.liquid_rho_val,
                ctx.n_species, ctx.num_aerosol_kinds, ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs, ptrs.species_density_arr, ptrs.aerosol_density_arr);

        });
        Gpu::synchronize();
    });

}

void CloudDropPC::PhaseExchange_SV (  int                                      a_lev,
                                      double                                   a_step_size,
                                      const MultiFab&                          a_fluid_density,
                                      const MultiFab&                          a_temp_mf,
                                      const MultiFab&                          a_press_mf,
                                      const MultiFab&                          a_air_density_mf,
                                      const MultiFab&                          a_sat_vap_press,
                                      const MultiFab&                          a_sat_vap_press_ice,
                                      const MultiFab&                          a_rel_humidity,
                                      const Vector<std::unique_ptr<MultiFab>>& a_nodal_z_coords )
{
    using namespace DropMassExchange_SV;

    BL_PROFILE("CloudDropPC::PhaseExchange_SV()");
    AMREX_ASSERT(a_lev >= 0 && a_lev <= finestLevel());

    const auto process_context = assembleProcessContext(a_lev);

    const std::unique_ptr<MultiFab>& phys_z_nodes = a_nodal_z_coords[a_lev];

    AMREX_ALWAYS_ASSERT((process_context.water_idx >= 0) && (process_context.ice_idx >= 0) && (process_context.water_idx != process_context.ice_idx));
    const SubstanceMaterial material_props(*(m_species_material[m_ice_slot]));
    const SubstanceMaterialCore& material_props_core = material_props;

    massRate<ParticleReal> droplet_growth_model{ static_cast<ParticleReal>(material_props_core.m_vaporization_heat),
                             static_cast<ParticleReal>(therm_cond_const),
                             static_cast<ParticleReal>(material_props_core.m_vapor_gas_const),
                             static_cast<ParticleReal>(material_props_core.m_mass_density) };

    visitParticleTiles(a_lev, process_context,
        [&](ParIterType&  , int grid, ParticleType* p_pbox,
            const DropletProcess::ParticleFieldPtrs& ptrs,
            const DropletProcess::ProcessSetup& ctx)
    {
        auto zheight_fn = (*phys_z_nodes)[grid].array();

        const auto& sat_vap_press_arr = a_sat_vap_press[grid].array();
        const auto& sat_vap_press_ice_arr = a_sat_vap_press_ice[grid].array();
        const auto& rel_humidity_arr = a_rel_humidity[grid].array();
        const auto& gas_density_arr = a_fluid_density[grid].array();
        const auto& temp_fab_view = a_temp_mf[grid].array();
        const auto& press_arr = a_press_mf[grid].array();
        const auto& humid_rho_arr = a_air_density_mf[grid].array();

        ParallelFor(ptrs.num_particles, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }
            if (ptrs.live_tag_ptr[i] == 0) { return; }

            auto droplet_phase = drop_phase(i, ctx.water_idx, ctx.ice_idx, ptrs.species_mass_ptrs);
            if (droplet_phase != DropletPhase::ice) { return; }

            if (ATMSIM::Interpolation::stencilBeyondZ(p, ctx.plo, ctx.dxi, zheight_fn)) { return; }

            constexpr int nf = static_cast<int>(InterpSlotSV::FIELD_COUNT);
            ParticleReal fv[nf];
            const Array4<const Real> fa[nf] = {
                sat_vap_press_arr, sat_vap_press_ice_arr, rel_humidity_arr,
                gas_density_arr, temp_fab_view, press_arr, humid_rho_arr
            };
            ATMSIM::Interpolation::sampleFields(
                p, ctx.plo, ctx.dxi, fa, fv, nf
            );
            const auto sat_pressure          = fv[static_cast<int>(InterpSlotSV::sat_pressure)];
            const auto e_sat_ratio_ice = fv[static_cast<int>(InterpSlotSV::e_sat_ratio_ice)];
            const auto sat_frac_val      = fv[static_cast<int>(InterpSlotSV::sat_frac_val)];
            const auto temperature    = fv[static_cast<int>(InterpSlotSV::temperature)];
            const auto pressure       = fv[static_cast<int>(InterpSlotSV::pressure)];
            const auto air_density  = fv[static_cast<int>(InterpSlotSV::air_density)];

            auto molecular_diffusivity = material_props_core.molecularDiffusivity(temperature, pressure);

            TI< massRate<ParticleReal>,
                ParticleReal > ti { droplet_growth_model, ParticleReal(a_step_size), ParticleReal(a_step_size), 100,
                                    ptrs.a_ptr[i], ptrs.c_ptr[i], ptrs.fall_speed_ptr[i],
                                    sat_frac_val, air_density, temperature, sat_pressure,
                                    ParticleReal(molecular_diffusivity),
                                    false };

            auto mass_prev = ptrs.species_mass_ptrs[ctx.ice_idx][i];
            auto vol_prev = sphere_volume_factor * ptrs.a_ptr[i]*ptrs.a_ptr[i]*ptrs.c_ptr[i];
            auto rho_ice_prev = mass_prev / vol_prev;

            bool success = false;
            auto mass_updated = mass_prev;
            ti.fe(mass_updated, success);
            AMREX_ALWAYS_ASSERT(success);

            const auto ice_mass_cutoff = amrex::ParticleReal(3.8403e-24);
            if (mass_updated <= ice_mass_cutoff) {
                ptrs.species_mass_ptrs[ctx.ice_idx][i] = zero;
                ptrs.a_ptr[i] = ptrs.c_ptr[i] = zero;
                ptrs.rime_mass_ptr[i] = zero;
                ptrs.monomer_count_ptr[i] = zero;
            } else {
                auto delta_mass = mass_updated - mass_prev;

                auto delta_vol = droplet_growth_model.massToVolume(  delta_mass, ptrs.a_ptr[i], ptrs.c_ptr[i], rho_ice_prev,
                                            sat_frac_val, temperature,  sat_pressure, e_sat_ratio_ice,
                                            molecular_diffusivity );
                auto vol_next = vol_prev + delta_vol;
                vol_next = std::max(vol_next, mass_updated/material_props_core.m_mass_density);
                auto rho_ice_next = mass_updated / vol_next;

                auto adjusted_growth = droplet_growth_model.adjustedGrowthRatio( delta_mass,
                                                     ptrs.a_ptr[i], ptrs.c_ptr[i], ptrs.fall_speed_ptr[i],
                                                     air_density, temperature, molecular_diffusivity );
                auto delta_logr = droplet_growth_model.logRadiusChange(adjusted_growth, std::log(vol_next/vol_prev));
                auto radial_new = ptrs.a_ptr[i] * std::exp(delta_logr);
                auto axial_new = ptrs.c_ptr[i] * std::exp(adjusted_growth*delta_logr);

                if (std::min(radial_new,axial_new) <= amrex::Real(1.0e-6)) {
                    rho_ice_next = material_props_core.m_mass_density;
                    vol_next = mass_updated / rho_ice_next;
                    axial_new = radial_new = std::cbrt(vol_next/sphere_volume_factor);
                }

                auto rime_mass_next = ptrs.rime_mass_ptr[i];
                if (delta_mass <= zero) { rime_mass_next = ptrs.rime_mass_ptr[i] * mass_updated/mass_prev; }

                ptrs.a_ptr[i] = radial_new;
                ptrs.c_ptr[i] = axial_new;
                ptrs.rime_mass_ptr[i] = rime_mass_next;
                ptrs.species_mass_ptrs[ctx.ice_idx][i] = mass_updated;
            }

            CloudDropPC::refreshDropAttributes(
                i, ptrs.radius_field_ptr, ptrs.particle_mass_ptr, ctx.water_idx, ctx.liquid_rho_val,
                ctx.n_species, ctx.num_aerosol_kinds, ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs, ptrs.species_density_arr, ptrs.aerosol_density_arr);

        });
        Gpu::synchronize();
    });

}

