#include <ATMSIM.H>

using namespace amrex;

void ATMSIM::advance_radiative_heating (int lev,
                             MultiFab& cons,
                             const double& advance_timestep)
{
    BL_PROFILE("ATMSIM::advance_radiative_heating()");

    const auto& topo_settings = solveConfig.topoShadeSettings;
    const bool shading_enabled = topo_settings.active();
    if (shading_enabled) {
        for (int l = 0; l <= lev; ++l) {
            if (terrain_shade_obj.geometry_valid(l)) { continue; }
            const MultiFab* lat = nullptr;
            const MultiFab* lon = nullptr;
            terrain_shade_obj.setup_geometry(l, topo_settings, *z_phys_nd[l],
                *mapfac[l][MapFactorField::m_x], *mapfac[l][MapFactorField::m_y], lat, lon,
                l < static_cast<int>(obstacle_top_heights.size()) ?
                    obstacle_top_heights[l].get() : nullptr);
        }
    }
    auto apply_terrain_shading = [&] () {
        const bool lev_sunlit_flag = solveConfig.radiation_type == RadiationKind::BiStream &&
            terrain_shade_obj.level_sunlit(lev);
        const bool recalc_shadows = solveConfig.radiation_type != RadiationKind::BiStream ||
            terrain_shade_obj.shadow_refresh_due(lev, t_old[lev] + start_time,
                topo_settings.shading_update_period, lev_sunlit_flag);
        Vector<MultiFab*> outputs;
        if (m_SfcBoundaryModel && solveConfig.rad_feeds_landmodel()) {
            outputs = m_SfcBoundaryModel->fetch_radiation_output_fields(lev);
        }
        terrain_shade_obj.apply(lev, topo_settings, outputs, recalc_shadows);
        if (solveConfig.radiation_type == RadiationKind::BiStream && recalc_shadows) {
            terrain_shade_obj.shadow_mark_refreshed(lev, t_old[lev] + start_time,
                                                       lev_sunlit_flag);
        }
        if (m_SfcBoundaryModel) { m_SfcBoundaryModel->scatter_radiation_outputs(lev); }
    };

    auto level_needs_interp = [&] (int l) -> bool
    {
        return rad_needs_interp_lev(l);
    };

    auto exclude_buildings_from_heating = [&] ()
    {
        if (solveConfig.radiation_type == RadiationKind::BiStream && twostream_solver.has_bldg_cover(lev)) {
            twostream_solver.mask_bldg_heating(lev, *heat_rate_mf[lev]);
            heat_rate_mf[lev]->FillBoundary(geom[lev].periodicity());
        }
    };

    auto interp_heating_from_coarse = [&] ()
    {
        if (!level_needs_interp(lev-1)) {
            heat_rate_mf[lev-1]->FillBoundary(geom[lev-1].periodicity());
            if (rad_flux_mf[lev-1]) {
                const IntVect per = geom[lev-1].periodicity().intVect();
                rad_flux_mf[lev-1]->FillBoundary(Periodicity(IntVect(per[0],per[1],0)));
            }
        }

        InterpFromCoarseLevel(*heat_rate_mf[lev], heat_rate_mf[lev]->nGrowVect(),
                              IntVect(0,0,0),
                              *heat_rate_mf[lev-1], 0, 0, 2,
                              geom[lev-1], geom[lev],
                              refRatio(lev-1), &cell_cons_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);

        if (rad_flux_mf[lev] && rad_flux_mf[lev-1]) {
            const int nc = rad_flux_mf[lev]->nComp();

            InterpFromCoarseLevel(*rad_flux_mf[lev], rad_flux_mf[lev]->nGrowVect(),
                                  IntVect(0,0,0),
                                  *rad_flux_mf[lev-1], 0, 0, nc,
                                  geom[lev-1], geom[lev],
                                  refRatio(lev-1), &cell_cons_interp,
                                  domain_bc_records, BoundaryFieldIds::state_bc);

            if (!level_needs_interp(lev)) {
                const int top_k_coarse = geom[lev-1].Domain().bigEnd(2);
                const int top_k_fine = geom[lev  ].Domain().bigEnd(2);

                auto extract_top_slab = [&] (const MultiFab& mf_in, int top_k_in, BoxArray& ba_out,
                                     DistributionMapping& out_map, Vector<int>& out_indices)
                {
                    const BoxArray&            ba_in = mf_in.boxArray();
                    const DistributionMapping& dist_map_in = mf_in.DistributionMap();
                    BoxList bl;
                    Vector<int> pmap;
                    for (int i = 0, n = int(ba_in.size()); i < n; ++i) {
                        if (ba_in[i].bigEnd(2) != top_k_in) { continue; }
                        Box b = ba_in[i];
                        b.setSmall(2, top_k_coarse); b.setBig(2, top_k_coarse);
                        bl.push_back(b);
                        pmap.push_back(dist_map_in[i]);
                        out_indices.push_back(i);
                    }
                    ba_out = BoxArray(std::move(bl));
                    out_map = DistributionMapping(std::move(pmap));
                };

                BoxArray            toa_coarse_boxes, toa_fine_boxes;
                DistributionMapping toa_coarse_map, toa_fine_map;
                Vector<int>         toa_coarse_indices, toa_fine_indices;
                extract_top_slab(*rad_flux_mf[lev-1], top_k_coarse, toa_coarse_boxes, toa_coarse_map, toa_coarse_indices);
                extract_top_slab(*rad_flux_mf[lev  ], top_k_fine, toa_fine_boxes, toa_fine_map, toa_fine_indices);

                MultiFab toa_coarse_data(toa_coarse_boxes, toa_coarse_map, nc, IntVect(1,1,0));
                MultiFab toa_fine_data(toa_fine_boxes, toa_fine_map, nc, 0);
                toa_coarse_data.setVal(zero);

                for (MFIter mfi(toa_coarse_data); mfi.isValid(); ++mfi) {
                    const Box& dbx = mfi.validbox();
                    Box sbx(dbx); sbx.shift(2, 1);
                    toa_coarse_data[mfi].template copy<RunOn::Device>(
                        (*rad_flux_mf[lev-1])[toa_coarse_indices[mfi.index()]], sbx, 0, dbx, 0, nc);
                }
                toa_coarse_data.FillBoundary(geom[lev-1].periodicity());

                IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);
                InterpFromCoarseLevel(toa_fine_data, IntVect(0,0,0),
                                      IntVect(0,0,0),
                                      toa_coarse_data, 0, 0, nc,
                                      geom[lev-1], geom[lev],
                                      ratio_2d, &cell_cons_interp,
                                      domain_bc_records, BoundaryFieldIds::state_bc);

                for (MFIter mfi(toa_fine_data); mfi.isValid(); ++mfi) {
                    const Box& sbx = mfi.validbox();
                    Box dbx(sbx); dbx.shift(2, top_k_fine + 1 - top_k_coarse);
                    (*rad_flux_mf[lev])[toa_fine_indices[mfi.index()]].template copy<RunOn::Device>(
                        toa_fine_data[mfi], sbx, 0, dbx, 0, nc);
                }
            }
        }

        if (solveConfig.radiation_type == RadiationKind::BiStream &&
            twostream_solver.supplies_veg_forcing(lev)) {
            const int coarse_prev_step = istep[lev-1] - 1;
            const DualStreamCanopyView parent = twostream_solver.canopy_view_for_step(lev-1, coarse_prev_step);
            if (!parent.beam || !parent.sun_incidence_cos) {
                Abort("sim.ibebal.radiativetransfer = two_stream: level " + std::to_string(lev)
                      + " needs the beam from level " + std::to_string(lev-1)
                      + " at its current step, but that level has no canopy_params forcing");
            }
            MultiFab* beam = twostream_solver.veg_beam_interp_source(lev);
            MultiFab* cosz = twostream_solver.veg_cosine_interp_source(lev);
            MultiFab* shortwave_refl = twostream_solver.veg_albedo_interp_source(lev);
            InterpFromCoarseLevel(*beam, IntVect(0,0,0), IntVect(0,0,0),
                                  *parent.beam, 0, 0, 1,
                                  geom[lev-1], geom[lev], refRatio(lev-1),
                                  &cell_cons_interp, domain_bc_records, BoundaryFieldIds::state_bc);
            const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);
            InterpFromCoarseLevel(*cosz, IntVect(0,0,0), IntVect(0,0,0),
                                  *parent.sun_incidence_cos, 0, 0, 1,
                                  geom[lev-1], geom[lev], ratio_2d,
                                  &cell_cons_interp, domain_bc_records, BoundaryFieldIds::state_bc);
            if (shortwave_refl) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(parent.ground_beam_albedo,
                    "A shallow IBSEB level requested ground shortwave_refl without its swept ancestor");
                InterpFromCoarseLevel(*shortwave_refl, IntVect(0,0,0), IntVect(0,0,0),
                                      *parent.ground_beam_albedo, 0, 0, 2,
                                      geom[lev-1], geom[lev], ratio_2d,
                                      &cell_cons_interp, domain_bc_records, BoundaryFieldIds::state_bc);
            }
            const IntVect per = geom[lev].periodicity().intVect();
            beam->FillBoundary(Periodicity(IntVect(per[0],per[1],0)));
            cosz->FillBoundary(Periodicity(IntVect(per[0],per[1],0)));
            if (shortwave_refl) { shortwave_refl->FillBoundary(Periodicity(IntVect(per[0],per[1],0))); }
            twostream_solver.mark_veg_interpolated(
                lev, istep[lev], twostream_solver.canopy_sample_time(lev-1, coarse_prev_step));
        }

        if (shading_enabled) {
            terrain_shade_obj.fill_from_coarse(lev);
            apply_terrain_shading();
        } else if (m_SfcBoundaryModel && solveConfig.rad_feeds_landmodel()) {
            const auto fine_output_fields = m_SfcBoundaryModel->fetch_radiation_output_fields(lev);
            const auto coarse_output_fields = m_SfcBoundaryModel->fetch_radiation_output_fields(lev-1);
            const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);
            for (int i = 0; i < fine_output_fields.size(); ++i) {
                if (!fine_output_fields[i] || !coarse_output_fields[i]) { continue; }

                BoxList coarse_box_group = coarse_output_fields[i]->boxArray().boxList();
                BoxList fine_boxes = fine_output_fields[i]->boxArray().boxList();
                for (Box& box : coarse_box_group) { box.setRange(2, 0); }
                for (Box& box : fine_boxes) { box.setRange(2, 0); }
                MultiFab coarse_plane_data(BoxArray(std::move(coarse_box_group)),
                                        coarse_output_fields[i]->DistributionMap(), 1, 0);
                MultiFab fine_plane_data(BoxArray(std::move(fine_boxes)),
                                      fine_output_fields[i]->DistributionMap(), 1, 0);

                for (MFIter mfi(coarse_plane_data); mfi.isValid(); ++mfi) {
                    const Box origin_valid_box = coarse_output_fields[i]->boxArray()[mfi.index()];
                    const Box& origin_fab_box = (*coarse_output_fields[i])[mfi.index()].box();
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                        origin_fab_box.smallEnd(2) <= 0 && origin_fab_box.bigEnd(2) >= 0,
                        "RadiativeTransfer output source must contain the k=0 surface plane in "
                        "its valid or ghost region");
                    const Box origin_slab = makeSlab(origin_valid_box, 2, 0);
                    coarse_plane_data[mfi].template copy<RunOn::Device>(
                        (*coarse_output_fields[i])[mfi.index()], origin_slab, 0, mfi.validbox(), 0, 1);
                }

                InterpFromCoarseLevel(fine_plane_data, IntVect(0,0,0),
                                      IntVect(0,0,0), coarse_plane_data, 0, 0, 1,
                                      geom[lev-1], geom[lev], ratio_2d, &pc_interp,
                                      domain_bc_records, BoundaryFieldIds::state_bc);

                for (MFIter mfi(fine_plane_data); mfi.isValid(); ++mfi) {
                    const Box target_valid_box = fine_output_fields[i]->boxArray()[mfi.index()];
                    const Box& target_fab_box = (*fine_output_fields[i])[mfi.index()].box();
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                        target_fab_box.smallEnd(2) <= 0 && target_fab_box.bigEnd(2) >= 0,
                        "RadiativeTransfer output destination must contain the k=0 surface plane in "
                        "its valid or ghost region");
                    const Box target_slab = makeSlab(target_valid_box, 2, 0);
                    (*fine_output_fields[i])[mfi.index()].template copy<RunOn::Device>(
                        fine_plane_data[mfi], mfi.validbox(), 0, target_slab, 0, 1);
                }
                m_SfcBoundaryModel->scatter_radiation_output(lev, i);
            }
        }
    };

    if (lev > 0 &&
        (solveConfig.rad_uses_iface() || solveConfig.radiation_type == RadiationKind::BiStream) &&
        lev < static_cast<int>(rad_interp_pending.size()) &&
        rad_interp_pending[lev]) {
        amrex::Print() << "Interpolating radiativetransfer layer_heating_rate rates and fluxes from level " << lev-1
                       << " to level " << lev << " on the first step after that level was built\n";
        interp_heating_from_coarse();
        exclude_buildings_from_heating();
        rad_interp_pending[lev] = 0;
        return;
    }

    if (solveConfig.rad_uses_iface()) {
        BL_PROFILE_VAR("ATMSIM::advance_radiative_heating():CORRELATED_K", ground_rad_region);

        MultiFab *latitude_ptr = nullptr;
        MultiFab *longitude_ptr = nullptr;
        MultiFab* temp_surf = (m_SurfaceLayer[Orientation(Direction::z, Orientation::low)]) ? m_SurfaceLayer[Orientation(Direction::z, Orientation::low)]->get_surf_theta(lev) : nullptr;

        Vector<const MultiFab*> land_input_ptrs(6, nullptr);
        Vector<MultiFab*> land_output_ptrs;

        if (m_SfcBoundaryModel) {
            land_input_ptrs = m_SfcBoundaryModel->fetch_radiation_channels(lev);
            if (solveConfig.rad_feeds_landmodel()) {
                land_output_ptrs = m_SfcBoundaryModel->fetch_radiation_output_fields(lev);
            }
        }

        const bool ground_rad_coupled = rrtmgp_lsm_obj.active() && ebal_runs_on(lev);
        if (ground_rad_coupled) {
            const MultiFab* surface_sensible_flux = nullptr;
            const MultiFab* surface_latent_flux = nullptr;
            ebal_sfc_layer_fluxes(lev, surface_sensible_flux, surface_latent_flux);
            rrtmgp_lsm_obj.populate_surface_forcing(lev, lsm, surface_sensible_flux, surface_latent_flux,
                                     geom[lev].Domain().smallEnd(2), ebal_sfc_maps(lev),
                                     land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get());
            land_input_ptrs = rrtmgp_lsm_obj.radiation_input_fields(lev);
        }

        if (shading_enabled) {
            land_output_ptrs = terrain_shade_obj.raw_field_ptrs(lev);
        }
        {
            const MultiFab* shoc_cloud_frac = nullptr;
            if (shoc_level_drivers[lev] && shoc_level_drivers[lev]->has_cloud_cover()) {
                const MultiFab& cf = shoc_level_drivers[lev]->shoc_cloud_frac_diagnostics();
                if (cf.boxArray() == cons.boxArray() && cf.DistributionMap() == cons.DistributionMap()) {
                    shoc_cloud_frac = &cf;
                }
            }
            rad[lev]->set_cloud_frac_field(shoc_cloud_frac);
        }

        double radiation_call_time = t_old[lev] + start_time;
        CloudFieldRef sgc;
        if (edmf_level_states[lev] && edmf_level_states[lev]->initialized() &&
            edmf_level_states[lev]->options().keep_bl_clouds > 0 &&
            edmf_level_states[lev]->state().boxArray() == cons.boxArray() &&
            edmf_level_states[lev]->state().DistributionMap() == cons.DistributionMap()) {
            sgc.mf      = &edmf_level_states[lev]->state();
            sgc.cloud_frac_comp = twohalf_edmf::StateSlot::pbl_cloud_fraction;
            sgc.cloud_water_comp = twohalf_edmf::StateSlot::bl_cloud_qc;
            sgc.ice_idx_slot = twohalf_edmf::StateSlot::bl_cloud_qi;
        }
        rad[lev]->set_cloud_refs(sgc);

        rad[lev]->Run(lev, istep[lev], radiation_call_time, advance_timestep,
                      cons.boxArray(), geom[lev], &(cons),
                      land_flag_lev[lev][0].get(), temp_surf,
                      land_input_ptrs, land_output_ptrs,
                      heat_rate_mf[lev].get(), rad_flux_mf[lev].get(),
                      z_phys_nd[lev].get()     , z_surface_node[lev].get(), latitude_ptr, longitude_ptr,
                      (shading_enabled && !terrain_shade_obj.forcing_valid(lev)) ||
                      (ground_rad_coupled && rrtmgp_lsm_obj.requires_radiation(lev)),
                      solar_decl_val, frac_day);

        if (rad[lev]->rad_just_updated()) {
            if (shading_enabled) {
                terrain_shade_obj.set_sun_state(lev,
                    double(frac_day) + 0.5*topo_settings.radiation_period*advance_timestep/86400.0,
                    double(solar_decl_val));
                apply_terrain_shading();
            } else if (m_SfcBoundaryModel) {
                m_SfcBoundaryModel->scatter_radiation_outputs(lev);
            }
        }

        if (ground_rad_coupled) {
            if (rad[lev]->rad_just_updated()) {
                rrtmgp_lsm_obj.capture(lev, *rad_flux_mf[lev], geom[lev].Domain().smallEnd(2));
            }
            rrtmgp_lsm_obj.compute_net_radiation(lev);
        }

        if (solveConfig.radiation_type != RadiationKind::None && !level_needs_interp(lev)) {
            heat_rate_mf[lev]->FillBoundary(geom[lev].periodicity());
        }

        if (lev > 0 && level_needs_interp(lev)) {
            interp_heating_from_coarse();
        }
    }
    else if (solveConfig.radiation_type == RadiationKind::BiStream) {
        bool nested_balance_flag = false;
        if (lev > 0 && level_needs_interp(lev)) {
            interp_heating_from_coarse();
            exclude_buildings_from_heating();
            if (!ebal_runs_on(lev)) { return; }
            if (!fill_ebal_nest_forcing(lev)) { twostream_solver.clear_nest_radiation(lev); return; }
            nested_balance_flag = true;
        }
        const MultiFab* latitude_ptr = nullptr;
        const MultiFab* longitude_ptr = nullptr;
        const MultiFab* temp_surf = (m_SurfaceLayer[Orientation::zlo()])
                               ? m_SurfaceLayer[Orientation::zlo()]->get_surf_theta(lev)
                               : nullptr;
        const MultiFab* surface_sensible_flux = nullptr;
        const MultiFab* surface_latent_flux = nullptr;
        ebal_sfc_layer_fluxes(lev, surface_sensible_flux, surface_latent_flux);
        Vector<const MultiFab*> radiation_input_fields(6, nullptr);
        bool multilayer_land_active = solveConfig.land_model_type == LandModelScheme::MULTIPHYS;
        if (m_SfcBoundaryModel) {
            radiation_input_fields = m_SfcBoundaryModel->fetch_radiation_channels(lev);
        }
        if (!nested_balance_flag) { ibebal_give_roofs(lev); }
        twostream_solver.advance(lev, istep[lev], t_old[lev], advance_timestep, "pre_dycore",
                               vars_prev[lev][Vars::cons], z_phys_nd[lev].get(), geom[lev],
                               lsm, radiation_input_fields, multilayer_land_active,
                               heat_rate_mf[lev].get(), rad_flux_mf[lev].get(),
                               temp_surf, surface_sensible_flux, surface_latent_flux, latitude_ptr, longitude_ptr,
                               t_old[lev] + start_time, datetime_on,
                               land_flag_lev[lev].empty() ? nullptr : land_flag_lev[lev][0].get(),
                               ebal_sfc_maps(lev));
        if (nested_balance_flag) { return; }

        if (m_SfcBoundaryModel && twostream_solver.has_land_forcing(lev)) {
            const bool sland_split = solveConfig.land_model_type == LandModelScheme::SLM;
            if (shading_enabled) {
                const MultiFab* sw = twostream_solver.land_forcing_sw_down(lev);
                const MultiFab* direct = twostream_solver.land_forcing_direct_shortwave(lev);
                const MultiFab* lw = twostream_solver.land_forcing_lw_down(lev);
                const MultiFab* land_cos_zenith = twostream_solver.land_forcing_zenith_cosine(lev);
                AMREX_ALWAYS_ASSERT(sw && direct && lw && land_cos_zenith);
                terrain_shade_obj.set_raw_from_radiation(lev, *sw, *direct, *lw, *land_cos_zenith,
                    solveConfig.radiationSettings.shortwave_visible_share);
                terrain_shade_obj.set_sun_state(lev, twostream_solver.solar_day_of_year(lev),
                    twostream_solver.calc_solar_decl(lev));
                apply_terrain_shading();
            } else {
                twostream_solver.store_land_forcing(lev,
                    m_SfcBoundaryModel->fetch_radiation_output_field(lev, "sw_flux_down"),
                    m_SfcBoundaryModel->fetch_radiation_output_field(lev, "lw_flux_down"),
                    m_SfcBoundaryModel->fetch_radiation_output_field(lev, "zenith_cosine_dst"),
                    sland_split ? m_SfcBoundaryModel->fetch_radiation_output_field(lev, "sw_flux_dn_dir_vis") : nullptr,
                    sland_split ? m_SfcBoundaryModel->fetch_radiation_output_field(lev, "sw_flux_dn_dir_nir") : nullptr,
                    sland_split ? m_SfcBoundaryModel->fetch_radiation_output_field(lev, "sw_flux_dn_dif_vis") : nullptr,
                    sland_split ? m_SfcBoundaryModel->fetch_radiation_output_field(lev, "sw_flux_dn_dif_nir") : nullptr);
                m_SfcBoundaryModel->scatter_radiation_outputs(lev);
            }
        }

        heat_rate_mf[lev]->FillBoundary(geom[lev].periodicity());
        if (rad_flux_mf[lev]) {
            const IntVect per = geom[lev].periodicity().intVect();
            rad_flux_mf[lev]->FillBoundary(Periodicity(IntVect(per[0],per[1],0)));
        }
    }
}
