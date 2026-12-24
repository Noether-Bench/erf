#include "AtmSim_SurfaceForcer.H"

#include "AMReX_Box.H"
#include "AMReX_MFIter.H"
#include <AMReX_PlotFileUtil.H>
#include "ATMSIM_HorizontalTiles.H"
#include "ATMSIM_RestartFieldLoader.H"

#include <algorithm>

using namespace amrex;

void SurfaceCoupler::blend_fields_by_weight (int lev, const amrex::MultiFab *land_store,
                                         amrex::MultiFab *land_scaled_out,
                                         const amrex::MultiFab *urban_store,
                                         amrex::MultiFab *urban_scaled_out)
{
    bool land_usable = (land_store != nullptr);
    bool urban_usable = (urban_store != nullptr);

    AMREX_ASSERT_WITH_MESSAGE(land_usable || urban_usable, "Need at least one pointer to apply weights");
    AMREX_ASSERT_WITH_MESSAGE(!land_usable || land_scaled_out != nullptr,
                              "Need a destination for weighted land data");
    AMREX_ASSERT_WITH_MESSAGE(!urban_usable || urban_scaled_out != nullptr,
                              "Need a destination for weighted urban_module data");
    AMREX_ASSERT_WITH_MESSAGE(land_store == nullptr || land_store != land_scaled_out,
                              "Weighted land data must use separate storage");
    AMREX_ASSERT_WITH_MESSAGE(urban_store == nullptr || urban_store != urban_scaled_out,
                              "Weighted urban_module data must use separate storage");

    AMREX_ALWAYS_ASSERT(m_weights_current);

    if (land_usable) {
        scale_model_field(lev, land_store, land_scaled_out, SurfaceSourceKind::NATURAL_SURFACE);
    }

    if (urban_usable) {
        scale_model_field(lev, urban_store, urban_scaled_out, SurfaceSourceKind::BUILT_UP);
    }
}

void SurfaceCoupler::scale_model_field (int lev, const amrex::MultiFab* source,
                                       amrex::MultiFab* weighted,
                                       SurfaceSourceKind type)
{
    AMREX_ASSERT(source != nullptr);
    AMREX_ASSERT(weighted != nullptr);

    for (MFIter mfi(*source, TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.tilebox();
        const auto surface_src_view = source->const_array(mfi);
        auto blended_arr = weighted->array(mfi);
        const bool apply_blend = m_source_mode[lev] == SurfaceSourceMode::Both;
        const auto blend_weight_arr = apply_blend
            ? wavg[lev]->const_array(mfi) : Array4<const Real>{};

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            blended_arr(i, j, k) = apply_blend
                ? surface_src_view(i, j, k) * blend_weight_arr(i, j, 0, type)
                : surface_src_view(i, j, k);
        });
    }

    weighted->FillBoundary(m_geom[lev].periodicity());
}


void SurfaceCoupler::compute_blend_weights (int lev, amrex::MultiFab* const urban_fraction,
                                             bool refresh_derived)
{
    m_previous_urban_frac[lev] = urban_fraction;
    const SurfaceSourceMode mode = m_source_mode[lev];
    if (mode == SurfaceSourceMode::None) {
        return;
    }

    if (refresh_derived || !m_weights_current) {
        compute_plain_mean(lev, urban_fraction);
    }

    const bool urban_switch = mode == SurfaceSourceMode::UrbanAlone ||
                           mode == SurfaceSourceMode::Both;
    const bool land_source_used = mode == SurfaceSourceMode::LandAlone ||
                          mode == SurfaceSourceMode::Both;
    const bool apply_blend = mode == SurfaceSourceMode::Both;
    const bool export_as_flux = m_exports_fluxes;
    const bool output_fields_declared =
        (land_source_used && m_output_fields_declared[SurfaceSourceKind::NATURAL_SURFACE]) ||
        (urban_switch && m_output_fields_declared[SurfaceSourceKind::BUILT_UP]);

    amrex::MultiFab* const outputs[] = {u_scale[lev].get(), tstar_mf[lev].get(), moisture_scale[lev].get(), temp_surf[lev].get()};

    const int active_field_count = (m_exports_fluxes) ? 5 : 4;

    if (m_surf_outputs_wanted[lev] && output_fields_declared && !apply_blend) {
        const auto& active_source_fields = land_source_used ? land_field_list : urban_field_list;
        const auto& active_source_data = land_source_used ? land_store_lev[lev] : urban_store_lev[lev];
        auto feed_for = [&] (const int field) -> const amrex::MultiFab* {
            if (field >= static_cast<int>(active_source_fields.size()) ||
                active_source_fields[field] < 0 ||
                active_source_fields[field] >= static_cast<int>(active_source_data.size())) {
                return nullptr;
            }
            return active_source_data[active_source_fields[field]];
        };

        const amrex::MultiFab* feed0 = feed_for(0);
        const amrex::MultiFab* source1 = feed_for(1);
        const amrex::MultiFab* source2 = feed_for(2);
        const amrex::MultiFab* source3 = feed_for(3);
        const amrex::MultiFab* feed4 = feed_for(4);

        for (MFIter mfi(*u_scale[lev], TileXYOnly()); mfi.isValid(); ++mfi)
        {
            const Box tbx = mfi.tilebox();
            const auto feed0_arr = feed0 ? feed0->const_array(mfi) : Array4<const Real>{};
            const auto feed1_arr = source1 ? source1->const_array(mfi) : Array4<const Real>{};
            const auto feed2_arr = source2 ? source2->const_array(mfi) : Array4<const Real>{};
            const auto feed3_arr = source3 ? source3->const_array(mfi) : Array4<const Real>{};
            const auto feed4_arr = feed4 ? feed4->const_array(mfi) : Array4<const Real>{};
            const int feed0_k = feed0 ? (land_source_used ? feed0->box(mfi.index()).bigEnd(2)
                                                      : feed0->box(mfi.index()).smallEnd(2)) : 0;
            const int feed1_k = source1 ? (land_source_used ? source1->box(mfi.index()).bigEnd(2)
                                                      : source1->box(mfi.index()).smallEnd(2)) : 0;
            const int feed2_k = source2 ? (land_source_used ? source2->box(mfi.index()).bigEnd(2)
                                                      : source2->box(mfi.index()).smallEnd(2)) : 0;
            const int feed3_k = source3 ? (land_source_used ? source3->box(mfi.index()).bigEnd(2)
                                                      : source3->box(mfi.index()).smallEnd(2)) : 0;
            const int feed4_k = feed4 ? (land_source_used ? feed4->box(mfi.index()).bigEnd(2)
                                                      : feed4->box(mfi.index()).smallEnd(2)) : 0;

            auto u_comp_view = u_scale[lev]->array(mfi);
            auto tstar_view = tstar_mf[lev]->array(mfi);
            auto moisture_arr = moisture_scale[lev]->array(mfi);
            auto surface_temp_arr = temp_surf[lev]->array(mfi);
            ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (export_as_flux) {
                    u_comp_view(i, j, k, 0)  = feed0_arr ? feed0_arr(i, j, feed0_k) : landsurf_missing;
                    u_comp_view(i, j, k, 1)  = feed1_arr ? feed1_arr(i, j, feed1_k) : landsurf_missing;
                    tstar_view(i, j, k)     = feed2_arr ? feed2_arr(i, j, feed2_k) : landsurf_missing;
                    moisture_arr(i, j, k)     = feed3_arr ? feed3_arr(i, j, feed3_k) : landsurf_missing;
                    surface_temp_arr(i, j, k) = feed4_arr ? feed4_arr(i, j, feed4_k) : landsurf_missing;
                } else {
                    u_comp_view(i, j, k, 0)  = feed0_arr ? feed0_arr(i, j, feed0_k) : landsurf_missing;
                    u_comp_view(i, j, k, 1)  = landsurf_missing;
                    tstar_view(i, j, k)     = feed1_arr ? feed1_arr(i, j, feed1_k) : landsurf_missing;
                    moisture_arr(i, j, k)     = feed2_arr ? feed2_arr(i, j, feed2_k) : landsurf_missing;
                    surface_temp_arr(i, j, k) = feed3_arr ? feed3_arr(i, j, feed3_k) : landsurf_missing;
                }
            });
        }

        u_scale[lev]->FillBoundary(m_geom[lev].periodicity());
        tstar_mf[lev]->FillBoundary(m_geom[lev].periodicity());
        moisture_scale[lev]->FillBoundary(m_geom[lev].periodicity());
        temp_surf[lev]->FillBoundary(m_geom[lev].periodicity());
    }

    if (m_surf_outputs_wanted[lev] && output_fields_declared && apply_blend) {
        if (!export_as_flux) {
            u_scale[lev]->setVal(landsurf_missing, 1, 1, 0);
        }
        for (int field = 0; field < active_field_count; ++field)
        {
            int output_field = (export_as_flux && field > 0) ? field - 1 : field;
            int comp = (export_as_flux && field < 2) ? field : 0;

            bool land_usable = (land_source_used &&
                               land_field_list[field] != -1 &&
                               land_store_lev[lev][land_field_list[field]]);

            bool urban_usable = (urban_switch &&
                                urban_field_list[field] != -1 &&
                                urban_store_lev[lev][urban_field_list[field]]);

            for (MFIter mfi(*u_scale[lev], TileXYOnly()); mfi.isValid(); ++mfi)
            {
                Box tbx = mfi.tilebox();

                const auto blend_weight_arr = apply_blend
                    ? wavg[lev]->const_array(mfi) : Array4<const Real>{};

                auto dest_view = outputs[output_field]->array(mfi);
                const amrex::MultiFab* land_field_mf = land_usable ? land_store_lev[lev][land_field_list[field]] : nullptr;
                const amrex::MultiFab* urban_field_mf = urban_usable ? urban_store_lev[lev][urban_field_list[field]] : nullptr;
                const int landsurf_kmax   = land_usable  ? land_field_mf->box(mfi.index()).bigEnd(2) : 0;
                const int urban_low_k = urban_usable ? urban_field_mf->box(mfi.index()).smallEnd(2) : 0;
                auto land_input_arr   = land_usable  ? land_field_mf->const_array(mfi) : Array4<const Real>{};
                auto urban_input_arr = urban_usable ? urban_field_mf->const_array(mfi) : Array4<const Real>{};

                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    if (land_usable && land_source_used && !urban_switch) {
                        dest_view(i, j, k, comp) = land_input_arr(i, j, landsurf_kmax);
                    } else if (urban_usable && urban_switch && !land_source_used) {
                        dest_view(i, j, k, comp) = urban_input_arr(i, j, urban_low_k);
                    } else {
                        const Real land_weight = blend_weight_arr(i, j, 0, SurfaceSourceKind::NATURAL_SURFACE );
                        const Real urban_weight  = blend_weight_arr(i, j, 0, SurfaceSourceKind::BUILT_UP);
                        const Real land = (land_weight > 0.0) ? (land_input_arr   ?   land_input_arr(i, j, landsurf_kmax  ) : landsurf_missing) : 0.0;
                        const Real urb  = (urban_weight  > 0.0) ? (urban_input_arr ? urban_input_arr(i, j, urban_low_k) : landsurf_missing) : 0.0;
                        dest_view(i, j, k, comp) = (is_valid_land_value(land) && is_valid_land_value(urb))
                                                  ? land * land_weight + urb * urban_weight : landsurf_missing;
                    }

                });
            }

            outputs[output_field]->FillBoundary(comp, 1, m_geom[lev].periodicity());
        }
    }

    if (refresh_derived && apply_blend && land_source_used) {
        for (int field = active_field_count; field < static_cast<int>(land_field_list.size()); ++field) {
            if (land_field_list[field] == -1) continue;
            if (has_mapping_for_index(lev, SurfaceSourceKind::NATURAL_SURFACE, land_field_list[field],
                                land_store_lev[lev][land_field_list[field]])) continue;
            const int field_slot = land_field_list[field];
            if (static_cast<int>(weighted_land_store_lev[lev].size()) <= field_slot) {
                weighted_land_store_lev[lev].resize(land_store_lev[lev].size());
            }
            if (weighted_land_store_lev[lev][field_slot] == nullptr) {
                const auto* source = land_store_lev[lev][field_slot];
                weighted_land_store_lev[lev][field_slot] = std::make_unique<MultiFab>(
                    source->boxArray(), source->DistributionMap(), source->nComp(),
                    source->nGrowVect());
            }
            scale_model_field(lev, land_store_lev[lev][field_slot],
                               weighted_land_store_lev[lev][field_slot].get(),
                               SurfaceSourceKind::NATURAL_SURFACE);
        }
    }

    if (refresh_derived && apply_blend && urban_switch) {
        for (int field = active_field_count; field < static_cast<int>(urban_field_list.size()); ++field) {
            if (urban_field_list[field] == -1) continue;
            if (has_mapping_for_index(lev, SurfaceSourceKind::BUILT_UP, urban_field_list[field],
                                urban_store_lev[lev][urban_field_list[field]])) continue;
            const int field_slot = urban_field_list[field];
            if (static_cast<int>(weighted_urban_store_lev[lev].size()) <= field_slot) {
                weighted_urban_store_lev[lev].resize(urban_store_lev[lev].size());
            }
            if (weighted_urban_store_lev[lev][field_slot] == nullptr) {
                const auto* source = urban_store_lev[lev][field_slot];
                weighted_urban_store_lev[lev][field_slot] = std::make_unique<MultiFab>(
                    source->boxArray(), source->DistributionMap(), source->nComp(),
                    source->nGrowVect());
            }
            scale_model_field(lev, urban_store_lev[lev][field_slot],
                               weighted_urban_store_lev[lev][field_slot].get(),
                               SurfaceSourceKind::BUILT_UP);
        }
    }

    blend_model_fields(lev, urban_fraction);

    if (!refresh_derived) { return; }

    for (auto& entry : radiation_input_registry) {
        const int land_slot = entry.second.map.first;
        const int urban_slot = entry.second.map.second;
        const bool land_usable = land_source_used && land_slot >= 0 &&
            land_slot < static_cast<int>(land_store_lev[lev].size()) &&
            land_store_lev[lev][land_slot] != nullptr;
        const bool urban_usable = urban_switch && urban_slot >= 0 &&
            urban_slot < static_cast<int>(urban_store_lev[lev].size()) &&
            urban_store_lev[lev][urban_slot] != nullptr;
        if (!(land_usable && urban_usable)) { continue; }

        if (entry.second.weighted[lev] == nullptr) {
            entry.second.weighted[lev] = std::make_unique<MultiFab>(
                m_plane_boxarray[lev], m_dmap[lev], 1, IntVect(1,1,0));
        }
        MultiFab& output = *entry.second.weighted[lev];
        const MultiFab& land = *land_store_lev[lev][land_slot];
        const MultiFab& urban_module = *urban_store_lev[lev][urban_slot];
        for (MFIter mfi(output, TileXYOnly()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto weights = wavg[lev]->const_array(mfi);
            const auto land_view = land.const_array(mfi);
            const auto urban_view = urban_module.const_array(mfi);
            const int land_cell = land.box(mfi.index()).bigEnd(2);
            const int urban_bottom_k = urban_module.box(mfi.index()).smallEnd(2);
            auto out = output.array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                out(i,j,k) = land_view(i,j,land_cell) * weights(i,j,0,SurfaceSourceKind::NATURAL_SURFACE) +
                             urban_view(i,j,urban_bottom_k) * weights(i,j,0,SurfaceSourceKind::BUILT_UP);
            });
        }
        output.FillBoundary(m_geom[lev].periodicity());
    }
}

void SurfaceCoupler::declare_radiation_input (const std::string& name,
                                             const std::pair<int, int>& map)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(map.first == -1 && map.second == -1),
                                     "A radiativetransfer input must have a provider mapping");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::find(radiation_names.begin(), radiation_names.end(), name) != radiation_names.end(),
        "Unknown canonical radiativetransfer input: " + name);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(map.first >= -1 && map.second >= -1,
                                     "RadiativeTransfer input indices must be -1 or nonnegative");
    if (map.first >= 0) {
        AMREX_ALWAYS_ASSERT(map.first < static_cast<int>(m_land_labels.size()));
    }
    if (map.second >= 0) {
        AMREX_ALWAYS_ASSERT(map.second < static_cast<int>(m_urban_labels.size()));
    }
    RadiationChannel field;
    field.map = map;
    field.weighted.resize(m_level_total);
    radiation_input_registry[name] = std::move(field);
    for (auto& level_list : rad_channels) { level_list.clear(); }
}

void SurfaceCoupler::declare_radiation_inputs (
    const std::unordered_map<std::string, std::pair<int, int>>& input_bindings)
{
    for (const auto& entry : input_bindings) {
        declare_radiation_input(entry.first, entry.second);
    }
}

void SurfaceCoupler::declare_radiation_output (const std::string& name,
                                              const std::pair<int, int>& map)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(map.first == -1 && map.second == -1),
                                     "A radiativetransfer output must have a provider mapping");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::find(rad_out_keys.begin(), rad_out_keys.end(), name) != rad_out_keys.end(),
        "Unknown canonical radiativetransfer output: " + name);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(map.first >= -1 && map.second >= -1,
                                     "RadiativeTransfer output indices must be -1 or nonnegative");
    if (map.first >= 0) {
        AMREX_ALWAYS_ASSERT(map.first < static_cast<int>(m_land_labels.size()));
    }
    if (map.second >= 0) {
        AMREX_ALWAYS_ASSERT(map.second < static_cast<int>(m_urban_labels.size()));
    }
    for (int lev = 0; lev < m_level_total; ++lev) {
        if (map.first >= 0 && map.first < static_cast<int>(land_store_lev[lev].size())) {
            verify_radiation_output_layout(lev, land_store_lev[lev][map.first]);
        }
        if (map.second >= 0 && map.second < static_cast<int>(urban_store_lev[lev].size())) {
            verify_radiation_output_layout(lev, urban_store_lev[lev][map.second]);
        }
    }
    RadiationChannel field;
    field.map = map;
    radiation_output_registry[name] = std::move(field);
    for (auto& level_list : radiation_output_fields) { level_list.clear(); }
}

void SurfaceCoupler::declare_radiation_outputs (
    const std::unordered_map<std::string, std::pair<int, int>>& output_bindings)
{
    for (const auto& entry : output_bindings) {
        declare_radiation_output(entry.first, entry.second);
    }
}

const Vector<MultiFab*> SurfaceCoupler::fetch_radiation_output_fields (int lev)
{
    if (!radiation_output_fields[lev].empty()) { return radiation_output_fields[lev]; }
    radiation_output_fields[lev].resize(rad_out_keys.size(), nullptr);
    const SurfaceSourceMode mode = m_source_mode[lev];
    const bool land_source_used = mode == SurfaceSourceMode::LandAlone ||
                          mode == SurfaceSourceMode::Both;
    const bool urban_switch = mode == SurfaceSourceMode::UrbanAlone ||
                           mode == SurfaceSourceMode::Both;
    for (int i = 0; i < static_cast<int>(rad_out_keys.size()); ++i) {
        auto it = radiation_output_registry.find(rad_out_keys[i]);
        if (it == radiation_output_registry.end()) { continue; }
        const int land_slot = it->second.map.first;
        const int urban_slot = it->second.map.second;
        const bool land_usable = land_source_used && land_slot >= 0 &&
            land_slot < static_cast<int>(land_store_lev[lev].size()) &&
            land_store_lev[lev][land_slot];
        const bool urban_usable = urban_switch && urban_slot >= 0 &&
            urban_slot < static_cast<int>(urban_store_lev[lev].size()) &&
            urban_store_lev[lev][urban_slot];
        if (land_usable) {
            verify_radiation_output_layout(lev, land_store_lev[lev][land_slot]);
            radiation_output_fields[lev][i] = land_store_lev[lev][land_slot];
        } else if (urban_usable) {
            radiation_output_fields[lev][i] = urban_store_lev[lev][urban_slot];
        }
        if (urban_usable) {
            verify_radiation_output_layout(lev, urban_store_lev[lev][urban_slot]);
        }
    }
    return radiation_output_fields[lev];
}

MultiFab* SurfaceCoupler::fetch_radiation_output_field (int lev, const std::string& name)
{
    const auto it = std::find(rad_out_keys.begin(), rad_out_keys.end(), name);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(it != rad_out_keys.end(),
                                     "Unknown canonical radiativetransfer output: " + name);
    return fetch_radiation_output_fields(lev)[static_cast<int>(it - rad_out_keys.begin())];
}

void SurfaceCoupler::verify_radiation_output_layout (int lev, const MultiFab* mf) const
{
    if (mf == nullptr) { return; }
    BoxList horizontal_box_list = mf->boxArray().boxList();
    const int z_ghost_count = mf->nGrowVect()[2];
    for (Box& box : horizontal_box_list) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            box.smallEnd(2) <= 0 && box.bigEnd(2) + z_ghost_count >= 0,
            "RadiativeTransfer output destination must contain the k=0 surface plane "
            "in its valid or ghost region");
        box.setRange(2, 0);
    }
    const BoxArray horizontal_boxarray(std::move(horizontal_box_list));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        horizontal_boxarray == m_plane_boxarray[lev] && mf->DistributionMap() == m_dmap[lev],
        "RadiativeTransfer output destination must match the level horizontal layout");
}

void SurfaceCoupler::scatter_radiation_outputs (int lev)
{
    for (int i = 0; i < static_cast<int>(rad_out_keys.size()); ++i) {
        scatter_radiation_output(lev, i);
    }
}

void SurfaceCoupler::scatter_radiation_output (int lev, int output_slot)
{
    AMREX_ALWAYS_ASSERT(output_slot >= 0 &&
                        output_slot < static_cast<int>(rad_out_keys.size()));
    auto it = radiation_output_registry.find(rad_out_keys[output_slot]);
    if (it == radiation_output_registry.end()) { return; }

    const int land_slot = it->second.map.first;
    const int urban_slot = it->second.map.second;
    const SurfaceSourceMode mode = m_source_mode[lev];
    const bool land_source_used = mode == SurfaceSourceMode::LandAlone ||
                          mode == SurfaceSourceMode::Both;
    const bool urban_switch = mode == SurfaceSourceMode::UrbanAlone ||
                           mode == SurfaceSourceMode::Both;
    MultiFab* lsm = (land_source_used && land_slot >= 0 && land_slot < static_cast<int>(land_store_lev[lev].size()))
        ? land_store_lev[lev][land_slot] : nullptr;
    MultiFab* urban_module = (urban_switch && urban_slot >= 0 && urban_slot < static_cast<int>(urban_store_lev[lev].size()))
        ? urban_store_lev[lev][urban_slot] : nullptr;

    if (lsm && urban_module && lsm != urban_module) {
        for (MFIter mfi(*urban_module, TileXYOnly()); mfi.isValid(); ++mfi) {
            const Box& source_box = (*lsm)[mfi].box();
            const Box& tgt_box_out = (*urban_module)[mfi].box();
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                source_box.smallEnd(2) <= 0 && source_box.bigEnd(2) >= 0 &&
                tgt_box_out.smallEnd(2) <= 0 && tgt_box_out.bigEnd(2) >= 0,
                "RadiativeTransfer output destinations must contain the k=0 surface plane");
            const Box shared_plane_box = makeSlab(source_box, 2, 0) & makeSlab(tgt_box_out, 2, 0);
            if (shared_plane_box.isEmpty()) { continue; }
            const auto source = (*lsm)[mfi].array();
            auto target = (*urban_module)[mfi].array();
            amrex::ParallelFor(shared_plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                target(i, j, k) = source(i, j, k);
            });
        }
    }
}

bool SurfaceCoupler::has_mapping_for_index (int lev, SurfaceSourceKind type, int field_slot,
                                    const amrex::MultiFab* mf) const
{
    for (const auto& entry : field_registry) {
        const Field& field = entry.second;

        const int mapped_slot = (type == SurfaceSourceKind::NATURAL_SURFACE)
            ? field.map.first : field.map.second;
        if (mapped_slot == field_slot) {
            return true;
        }

        if (field.map.first == -1 && field.map.second == -1 && mf != nullptr) {
            const auto& ptrs = (type == SurfaceSourceKind::NATURAL_SURFACE)
                ? field.land_data_ptr : field.urban_ptrs;
            if (lev < static_cast<int>(ptrs.size()) && ptrs[lev] == mf) {
                return true;
            }
        }
    }

    for (const auto& entry : radiation_input_registry) {
        const auto& map = entry.second.map;
        const int mapped_slot = (type == SurfaceSourceKind::NATURAL_SURFACE)
            ? map.first : map.second;
        if (mapped_slot == field_slot) {
            return true;
        }
    }

    return false;
}

void SurfaceCoupler::compute_plain_mean (int lev, amrex::MultiFab* const urban_fraction)
{
    const SurfaceSourceMode mode = m_source_mode[lev];

    if (urban_fraction == nullptr) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            mode != SurfaceSourceMode::Both,
            "CityCanopy fraction is required when both land and urban_module models are enabled");
    }

    if (mode != SurfaceSourceMode::Both) {
        m_weights_current = true;
        return;
    }

    for (MFIter mfi(*wavg[lev], TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.tilebox();
        tbx = tbx.makeSlab(2, 0);

        auto urban_share_arr = (urban_fraction != nullptr) ? urban_fraction->const_array(mfi) : Array4<const Real>{};
        auto blend_weight_arr = wavg[lev]->array(mfi);

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int  )
        {
            blend_weight_arr(i, j, 0, SurfaceSourceKind::BUILT_UP) = urban_share_arr(i, j, 0);
            blend_weight_arr(i, j, 0, SurfaceSourceKind::NATURAL_SURFACE) = 1.0 - urban_share_arr(i, j, 0);
        });
    }

    m_weights_current = true;
}

void SurfaceCoupler::declare_field_map (std::string name, const std::pair<int, int> &land_urban_map, bool fill_boundary)
{
    amrex::Print() << " adding mapping between LSM<->CityCanopy fields <"<<land_urban_map.first << "," << land_urban_map.second << "> to common surface name " << name << std::endl;

    AMREX_ALWAYS_ASSERT(!(land_urban_map.first == -1 && land_urban_map.second == -1));
    if (field_registry.find(name) == field_registry.end()) {

        Field field;
        field.map = land_urban_map;
        field.field_mf_index = -1;
        field.refresh_boundary_flag = fill_boundary;

        amrex::Vector<std::unique_ptr<amrex::MultiFab>> per_level_fabs(m_level_total);
        fields.push_back(std::move(per_level_fabs));
        field.field_mf_index = fields.size() - 1;

        amrex::Print() << "    -- created at ind = " << field.field_mf_index << std::endl;

        field_registry.insert({name, field});
    } else {
        return;
    }
}

void SurfaceCoupler::declare_field_map (std::string name, amrex::Vector<amrex::MultiFab*> &land_lev_mf, amrex::Vector<amrex::MultiFab*> &urban_lev_mf, bool fill_boundary)
{
    AMREX_ALWAYS_ASSERT(land_lev_mf.size() > 0);
    amrex::Print() << " adding mapping between LSM<->CityCanopy mfs <"<<land_lev_mf[0] << "," << urban_lev_mf[0] << "> to common surface name " << name << std::endl;

    AMREX_ALWAYS_ASSERT(land_lev_mf.size() == urban_lev_mf.size());
    if (field_registry.find(name) == field_registry.end()) {

        Field field;
        field.map = std::pair<int,int>(-1,-1);
        field.field_mf_index = -1;
        field.refresh_boundary_flag = fill_boundary;
        field.land_data_ptr = land_lev_mf;
        field.urban_ptrs = urban_lev_mf;

        amrex::Vector<std::unique_ptr<amrex::MultiFab>> per_level_fabs(m_level_total);
        fields.push_back(std::move(per_level_fabs));
        field.field_mf_index = fields.size() - 1;

        amrex::Print() << "    -- created at ind = " << field.field_mf_index << std::endl;

        field_registry.insert({name, field});
    } else {
        return;
    }
}

void SurfaceCoupler::bind_field_map_pointers (const std::string& name, int lev,
                                           amrex::MultiFab* land_field_mf,
                                           amrex::MultiFab* urban_field_mf)
{
    auto field_iter = field_registry.find(name);
    AMREX_ALWAYS_ASSERT(field_iter != field_registry.end());

    Field& field = field_iter->second;
    AMREX_ALWAYS_ASSERT(field.map.first == -1 && field.map.second == -1);
    if (static_cast<int>(field.land_data_ptr.size()) < m_level_total) {
        field.land_data_ptr.resize(m_level_total, nullptr);
        field.urban_ptrs.resize(m_level_total, nullptr);
    }
    AMREX_ALWAYS_ASSERT(lev < m_level_total);
    field.land_data_ptr[lev] = land_field_mf;
    field.urban_ptrs[lev] = urban_field_mf;
}

void SurfaceCoupler::enable_field_map (const std::string& name, const bool persistent)
{
    auto field_iter = field_registry.find(name);
    if (field_iter == field_registry.end()) { return; }

    Field& field = field_iter->second;
    field.active = true;
    field.persistent_user = field.persistent_user || persistent;
    if (field.field_mf_index == -1) {
        field.field_mf_index = static_cast<int>(fields.size());
        fields.emplace_back(m_level_total);
    }

    for (int lev = 0; lev < m_level_total; ++lev) {
        if (fields[field.field_mf_index][lev] == nullptr) {
            fields[field.field_mf_index][lev] = std::make_unique<amrex::MultiFab>(
                m_plane_boxarray[lev], m_dmap[lev], 1, IntVect(1,1,0));
            fields[field.field_mf_index][lev]->setVal(0.0);
        }
    }
}

void SurfaceCoupler::enable_all_field_maps (const bool persistent)
{
    for (const auto& entry : field_registry) {
        enable_field_map(entry.first, persistent);
    }
}

void SurfaceCoupler::disable_temporary_field_maps ()
{
    for (auto& entry : field_registry) {
        Field& field = entry.second;
        if (field.persistent_user) { continue; }
        field.active = false;
        if (field.field_mf_index == -1) { continue; }
        for (auto& mf : fields[field.field_mf_index]) {
            mf.reset();
        }
    }
}

void SurfaceCoupler::blend_model_fields (int lev, amrex::MultiFab* const  )
{
    const SurfaceSourceMode mode = m_source_mode[lev];
    const bool land_source_used = mode == SurfaceSourceMode::LandAlone ||
                          mode == SurfaceSourceMode::Both;
    const bool urban_switch = mode == SurfaceSourceMode::UrbanAlone ||
                           mode == SurfaceSourceMode::Both;

    for (auto &field : field_registry)
    {
        if (!field.second.active) { continue; }
        int mf_slot = field.second.field_mf_index;
        AMREX_ASSERT(mf_slot != -1);

        int landsurf_field_idx = field.second.map.first;
        int urban_map_slot = field.second.map.second;

        bool land_usable = (land_source_used &&
                           landsurf_field_idx != -1 &&
                           land_store_lev[lev][landsurf_field_idx]);

        bool urban_usable = (urban_switch &&
                            urban_map_slot != -1 &&
                            urban_store_lev[lev][urban_map_slot]);

        bool use_direct_ptrs = false;
        if (landsurf_field_idx == -1 && urban_map_slot == -1) {
            use_direct_ptrs = true;
            land_usable = (land_source_used && field.second.land_data_ptr[lev]);
            urban_usable = (urban_switch && field.second.urban_ptrs[lev]);
        }

        for (MFIter mfi(*fields[mf_slot][lev], TileXYOnly()); mfi.isValid(); ++mfi)
        {
            Box tbx = mfi.tilebox();
            const auto blend_weight_arr = (mode == SurfaceSourceMode::Both)
                ? wavg[lev]->const_array(mfi) : Array4<const Real>{};

            auto dest_view = fields[mf_slot][lev]->array(mfi);
            const amrex::MultiFab *land_field_mf = (use_direct_ptrs) ? field.second.land_data_ptr[lev] : (landsurf_field_idx != -1 ? land_store_lev[lev][landsurf_field_idx] : nullptr);
            const amrex::MultiFab *urban_source_mf = (use_direct_ptrs) ? field.second.urban_ptrs[lev] : (urban_map_slot != -1 ? urban_store_lev[lev][urban_map_slot] : nullptr);

            auto land_input_arr = (land_usable) ? land_field_mf->const_array(mfi) : Array4<const Real>{};
            auto urban_input_arr = (urban_usable) ? urban_source_mf->const_array(mfi) : Array4<const Real>{};

            if (land_usable && !urban_usable) {
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    dest_view(i, j, k) = land_input_arr(i, j, k);
                });
            } else if (!land_usable && urban_usable) {
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    dest_view(i, j, k) = urban_input_arr(i, j, k);
                });
            } else {
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real land = (land_input_arr) ? land_input_arr(i, j, k) * blend_weight_arr(i, j, 0, SurfaceSourceKind::NATURAL_SURFACE) : 0.0;
                    Real urb  = (urban_input_arr) ? urban_input_arr(i, j, k) * blend_weight_arr(i, j, 0, SurfaceSourceKind::BUILT_UP) : 0.0;

                    dest_view(i, j, k) = land + urb;
                });
            }
        }
        if (field.second.refresh_boundary_flag) {
            fields[mf_slot][lev]->FillBoundary(m_geom[lev].periodicity());
        }
    }
}


void SurfaceCoupler::dump_plotfile (const int &last_level, const amrex::Real &time, const std::string &plotfile_stem, const amrex::Vector<int> &level_steps, const amrex::Vector<amrex::IntVect> &ref_ratio)
{
    want_surf_outputs(false);
    enable_all_field_maps(false);
    std::string plotfilename = amrex::Concatenate(plotfile_stem + "2D_", level_steps[0], 5);

    const int active_field_count = (m_exports_fluxes) ? 5 : 4;
    const int plot_component_count = active_field_count + 2 + field_registry.size();
    IntVect ng(0, 0, 0);

    amrex::Vector<std::string> varnames(active_field_count);

    amrex::Vector<amrex::MultiFab> fab(last_level+1);
    for (int lev = 0; lev <= last_level; lev++) {
        compute_blend_weights(lev, m_previous_urban_frac[lev], false);
        amrex::MultiFab* const outputs[] = {u_scale[lev].get(), tstar_mf[lev].get(), moisture_scale[lev].get(), temp_surf[lev].get()};
        fab[lev].define(outputs[0]->boxArray(), m_dmap[lev], plot_component_count, ng);


        for (int field=0; field < active_field_count; field++)
        {
            int output_field = (m_exports_fluxes && field > 0) ? field - 1 : field;
            int comp = (m_exports_fluxes && field < 2) ? field : 0;

            MultiFab::Copy(fab[lev], *(outputs[output_field]), comp, field, 1, ng);

            varnames[field] = output_var_names[field];
        }

        for (MFIter mfi(fab[lev], TileXYOnly()); mfi.isValid(); ++mfi) {
            const auto out = fab[lev].array(mfi);
            ParallelFor(mfi.tilebox(), active_field_count,
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                if (!is_valid_land_value(out(i,j,k,n))) { out(i,j,k,n) = 0.0; }
            });
        }

        int nout = active_field_count;

        MultiFab land_mask_scratch = amrex::ToMultiFab(*m_land_mask[lev]);
        MultiFab::Copy(fab[lev], land_mask_scratch, 0, nout, 1, ng);
        nout++;
        MultiFab::Copy(fab[lev], *fetch_weight_factors(lev), SurfaceSourceKind::BUILT_UP, nout, 1, ng);
        nout++;

        if (lev == 0) {
            varnames.push_back("land_flag");
            varnames.push_back("city_fraction");
        }

        for (auto &field : field_registry) {
            MultiFab::Copy(fab[lev], *(fields[field.second.field_mf_index][lev]), 0, nout, 1, ng);
            if (lev == 0) {
                varnames.push_back(field.first);
            }
            nout++;
        }

        AMREX_ALWAYS_ASSERT(varnames.size() == plot_component_count);
    }

    amrex::WriteMultiLevelPlotfile(plotfilename, last_level+1, GetVecOfConstPtrs(fab), varnames, m_slab_geoms, time, level_steps, ref_ratio);
    disable_temporary_field_maps();
    free_transient_surface_outputs();
}

void
SurfaceCoupler::GotoNextLine (std::istream& is)
{
    constexpr std::streamsize bl_ignore_max { 100000 };
    is.ignore(bl_ignore_max, '\n');
}

void SurfaceCoupler::SaveSnapshot (const std::string &checkpointname)
{
    want_surf_outputs(false);
    enable_all_field_maps(false);
    auto io_start_time = amrex::second();

    if (ParallelDescriptor::IOProcessor()) {

        amrex::Print() << " Writing SurfaceCoupler checkpoint " << std::endl;

        std::string HeaderFileName(checkpointname + "/SurfaceModel_Header");
        VisMF::IO_Buffer io_buffer(VisMF::IO_Buffer_Size);
        std::ofstream HeaderFile;
        HeaderFile.rdbuf()->pubsetbuf(io_buffer.dataPtr(), io_buffer.size());
        HeaderFile.open(HeaderFileName.c_str(), std::ofstream::out   |
                                                std::ofstream::trunc |
                                                std::ofstream::binary);
        if(! HeaderFile.good()) {
            FileOpenFailed(HeaderFileName);
        }

        HeaderFile.precision(17);

        HeaderFile << "Checkpoint file for SurfaceCoupler\n";

        HeaderFile << m_level_total << "\n";

        HeaderFile << m_urban_active << "\n";
        HeaderFile << m_land_active << "\n";
        HeaderFile << m_exports_fluxes << "\n";
        HeaderFile << m_weights_current << "\n";
        HeaderFile << m_fields_ready << "\n";
        HeaderFile << "\n";

        for (int lev = 0; lev < m_level_total; lev++) {
            m_ba[lev].writeOn(HeaderFile);
            HeaderFile << '\n';

        }
        HeaderFile << '\n';
        for (int lev = 0; lev < m_level_total; lev++) {
            m_plane_boxarray[lev].writeOn(HeaderFile);
            HeaderFile << '\n';
        }
        HeaderFile << '\n';

        for (int i = 0; i < static_cast<int>(land_field_list.size()); ++i) {
            HeaderFile << land_field_list[i] << " ";
        }
        HeaderFile << '\n';

        for (int i = 0; i < static_cast<int>(urban_field_list.size()); ++i) {
            HeaderFile << urban_field_list[i] << " ";
        }
        HeaderFile << '\n';

        HeaderFile << '\n';
        HeaderFile << field_registry.size() << "\n";
        for (auto &field : field_registry) {
            HeaderFile << field.first << " " << field.second.field_mf_index << " " << field.second.map.first << " " << field.second.map.second << " " << field.second.refresh_boundary_flag << '\n';
        }
        HeaderFile << '\n';
        HeaderFile.flush();
        if (!HeaderFile.good()) {
            amrex::Abort("SurfaceCoupler: failed writing " + HeaderFileName);
        }
    }

    amrex::ParallelDescriptor::Barrier();

    const std::string prefix = "SurfaceModel_";

    for (int lev = 0; lev < m_level_total; lev++) {
        IntVect ng(1,1,0);
        compute_blend_weights(lev, m_previous_urban_frac[lev], false);

        {
            MultiFab mf(m_plane_boxarray[lev],m_dmap[lev],2,ng);
            MultiFab::Copy(mf,*u_scale[lev],0,0,2,ng);
            VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "ustar"));

            MultiFab::Copy(mf,*fetch_weight_factors(lev),0,0,2,ng);
            VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "wavg"));
        }

        MultiFab mf(m_plane_boxarray[lev],m_dmap[lev],1,ng);

        MultiFab::Copy(mf,*tstar_mf[lev],0,0,1,ng);
        VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "temp_star"));

        MultiFab::Copy(mf,*moisture_scale[lev],0,0,1,ng);
        VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "moist_star"));

        MultiFab::Copy(mf,*temp_surf[lev],0,0,1,ng);
        VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "sfc_tsurf_slot"));

        for (auto &field : field_registry) {
            MultiFab::Copy(mf, *(fields[field.second.field_mf_index][lev]), 0, 0, 1, ng);
            VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "_f_" + field.first));
        }
    }

    auto io_elapsed_time = amrex::second() - io_start_time;
    disable_temporary_field_maps();
    free_transient_surface_outputs();
    ParallelDescriptor::ReduceRealMax(io_elapsed_time,ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "    SurfaceCoupler Checkpoint write time = " << io_elapsed_time << " seconds." << '\n';
}

void SurfaceCoupler::RestoreSnapshot (const std::string &checkpointname)
{
    want_surf_outputs(false);
    enable_all_field_maps(false);
    auto io_start_time = amrex::second();

    amrex::Print() << " Reading SurfaceCoupler checkpoint " << std::endl;

    auto snapshot_error = [&] (const std::string& message) {
        amrex::Abort("SurfaceCoupler checkpoint '" + checkpointname + "': " + message);
    };

    const std::string File(checkpointname + "/SurfaceModel_Header");
    if (!atmsim_checkpoint::path_present_on_io(File)) {
        snapshot_error("missing SurfaceModel_Header");
    }

    Vector<char> fileCharPtr;
    ParallelDescriptor::ReadAndBcastFile(File, fileCharPtr);
    std::string fileCharPtrString(fileCharPtr.dataPtr(), fileCharPtr.size());
    std::istringstream is(fileCharPtrString, std::istringstream::in);

    std::string line;

    if (!std::getline(is, line) || line != "Checkpoint file for SurfaceCoupler") {
        snapshot_error("invalid or truncated header title");
    }

    int saved_nlevs = -1;
    if (!(is >> saved_nlevs) || saved_nlevs < 1) {
        snapshot_error("invalid number of levels");
    }

    bool saved_use_urban = false;
    bool saved_use_land = false;
    bool saved_export_fluxes = false;
    bool saved_weights_updated = false;
    bool saved_fields_are_valid = false;
    if (!(is >> saved_use_urban >> saved_use_land >> saved_export_fluxes >> saved_weights_updated
             >> saved_fields_are_valid)) {
        snapshot_error("invalid flags in header");
    }
    GotoNextLine(is);

    if (saved_nlevs != m_level_total) {
        snapshot_error("level count mismatch: checkpoint has " + std::to_string(saved_nlevs) +
                         ", current SurfaceCoupler has " + std::to_string(m_level_total));
    }
    if (saved_use_urban != m_urban_active || saved_use_land != m_land_active ||
        saved_export_fluxes != m_exports_fluxes) {
        snapshot_error("model configuration flags do not match the current SurfaceCoupler");
    }

    amrex::Vector<amrex::BoxArray> saved_ba(saved_nlevs);
    amrex::Vector<amrex::BoxArray> saved_ba2d(saved_nlevs);
    for (int lev = 0; lev < saved_nlevs; ++lev) {
        saved_ba[lev].readFrom(is);
        if (!is) snapshot_error("invalid 3D BoxArray for level " + std::to_string(lev));
        GotoNextLine(is);
    }
    GotoNextLine(is);
    for (int lev = 0; lev < saved_nlevs; ++lev) {
        saved_ba2d[lev].readFrom(is);
        if (!is) snapshot_error("invalid 2D BoxArray for level " + std::to_string(lev));
        GotoNextLine(is);
    }
    GotoNextLine(is);

    const std::string domain_hint =
        "; the SurfaceCoupler checkpoint can be read back on a different decomposition, but not "
        "on a different domain -- check that the restart uses the same grid extents and "
        "refinement as the run that wrote the checkpoint";
    amrex::Vector<amrex::DistributionMapping> saved_dmap(saved_nlevs);
    for (int lev = 0; lev < saved_nlevs; ++lev) {
        if (saved_ba[lev].minimalBox() != m_ba[lev].minimalBox()) {
            snapshot_error("3D domain coverage mismatch at level " + std::to_string(lev) +
                             domain_hint);
        }
        if (saved_ba2d[lev].minimalBox() != m_plane_boxarray[lev].minimalBox()) {
            snapshot_error("2D domain coverage mismatch at level " + std::to_string(lev) +
                             domain_hint);
        }
        saved_dmap[lev].define(saved_ba2d[lev]);
    }

    if (!std::getline(is, line)) {
        snapshot_error("missing LSM field list");
    }
    amrex::Vector<int> saved_land_fields;
    std::istringstream land_line_stream(line);
    int field_slot = -1;
    while (land_line_stream >> field_slot) saved_land_fields.push_back(field_slot);

    if (!std::getline(is, line)) {
        snapshot_error("missing urban_module field list");
    }
    amrex::Vector<int> saved_urban_fields;
    std::istringstream urban_line_stream(line);
    while (urban_line_stream >> field_slot) saved_urban_fields.push_back(field_slot);
    GotoNextLine(is);

    auto slots_match = [] (const amrex::Vector<int>& a, const amrex::Vector<int>& b) {
        if (a.size() != b.size()) return false;
        for (int i = 0; i < static_cast<int>(a.size()); ++i) {
            if ((a[i] == -1) != (b[i] == -1)) return false;
        }
        return true;
    };
    if (!slots_match(saved_land_fields, land_field_list) || !slots_match(saved_urban_fields, urban_field_list)) {
        snapshot_error("model field lists do not match the current SurfaceCoupler");
    }

    int active_field_count = 0;
    if (!(is >> active_field_count) || active_field_count < 0) {
        snapshot_error("invalid mapped-field count");
    }
    GotoNextLine(is);

    if (active_field_count != static_cast<int>(field_registry.size())) {
        snapshot_error("mapped-field count does not match the current SurfaceCoupler");
    }

    amrex::Vector<std::string> snapshot_field_names;
    for (int i = 0; i < active_field_count; i++) {
        if (!std::getline(is, line)) {
            snapshot_error("missing mapped-field entry " + std::to_string(i));
        }
        std::istringstream lis(line);

        std::string sampled_var_name;
        int saved_mf_slot = -1;
        int land_ind = -1;
        int urban_ind = -1;
        int fill_bound_int = -1;
        if (!(lis >> sampled_var_name >> saved_mf_slot >> land_ind >> urban_ind >> fill_bound_int) ||
            saved_mf_slot < 0 || land_ind < -1 || urban_ind < -1 ||
            (fill_bound_int != 0 && fill_bound_int != 1)) {
            snapshot_error("invalid mapped-field entry for '" + sampled_var_name + "'");
        }
        const bool refresh_boundary_flag = (fill_bound_int != 0);

        auto field_iter = field_registry.find(sampled_var_name);
        if (field_iter == field_registry.end()) {
            snapshot_error("checkpoint mapping '" + sampled_var_name + "' is not registered");
        }
        for (const auto& earlier_field : snapshot_field_names) {
            if (earlier_field == sampled_var_name) {
                snapshot_error("duplicate mapped-field entry for '" + sampled_var_name + "'");
            }
        }
        snapshot_field_names.push_back(sampled_var_name);
        const auto &field = field_iter->second;
        if (field.field_mf_index < 0 || field.field_mf_index >= static_cast<int>(fields.size())) {
            snapshot_error("current mapped-field storage is invalid for '" + sampled_var_name + "'");
        }
        if (static_cast<int>(fields[field.field_mf_index].size()) != m_level_total) {
            snapshot_error("current mapped-field level storage is invalid for '" + sampled_var_name + "'");
        }
        if ((field.map.first == -1) != (land_ind == -1) ||
            (field.map.second == -1) != (urban_ind == -1) ||
            field.refresh_boundary_flag != refresh_boundary_flag) {
            snapshot_error("mapped-field metadata mismatch for '" + sampled_var_name + "'");
        }
        if (land_ind == -1 && urban_ind == -1) {
            if (static_cast<int>(field.land_data_ptr.size()) != m_level_total ||
                static_cast<int>(field.urban_ptrs.size()) != m_level_total) {
                snapshot_error("pointer mapping has the wrong number of levels for '" + sampled_var_name + "'");
            }
            for (int lev = 0; lev < m_level_total; ++lev) {
                if (fields[field.field_mf_index][lev] == nullptr) {
                    snapshot_error("mapped-field storage is missing at level " +
                                     std::to_string(lev) + " for '" + sampled_var_name + "'");
                }
            }
        } else {
            for (int lev = 0; lev < m_level_total; ++lev) {
                const bool bad_land_slot =
                    !land_store_lev[lev].empty() &&
                    field.map.first >= static_cast<int>(land_store_lev[lev].size());
                const bool bad_urban_slot =
                    !urban_store_lev[lev].empty() &&
                    field.map.second >= static_cast<int>(urban_store_lev[lev].size());
                if (bad_land_slot || bad_urban_slot) {
                    snapshot_error("mapped-field index is out of range for '" + sampled_var_name + "'");
                }
                if (fields[field.field_mf_index][lev] == nullptr) {
                    snapshot_error("mapped-field storage is missing at level " +
                                     std::to_string(lev) + " for '" + sampled_var_name + "'");
                }
            }
        }
        amrex::ignore_unused(saved_mf_slot);
    }

    const std::string prefix = "SurfaceModel_";

    IntVect ng = IntVect(1,1,0);
    auto verify_mf_header = [&] (const std::string& name, int lev, int ncomp) {
        const std::string header_name = name + "_H";
        if (!atmsim_checkpoint::path_present_on_io(header_name)) {
            snapshot_error("missing MultiFab header '" + header_name + "'");
        }

        Vector<char> mf_header_bytes;
        ParallelDescriptor::ReadAndBcastFile(header_name, mf_header_bytes);
        std::istringstream mf_header_stream(
            std::string(mf_header_bytes.dataPtr(), mf_header_bytes.size()), std::istringstream::in);
        VisMF::Header header;
        if (!(mf_header_stream >> header)) {
            snapshot_error("invalid MultiFab header '" + header_name + "'");
        }
        if (header.m_ncomp != ncomp || header.m_ngrow != ng ||
            !(header.m_ba == saved_ba2d[lev])) {
            snapshot_error("MultiFab layout mismatch for level " + std::to_string(lev) +
                             " in '" + name + "'");
        }
        if (static_cast<amrex::Long>(header.m_fod.size()) != saved_ba2d[lev].size()) {
            snapshot_error("MultiFab FAB count mismatch for level " + std::to_string(lev) +
                             " in '" + name + "'");
        }
        if (ParallelDescriptor::IOProcessor()) {
            const std::string data_dir = VisMF::DirName(name);
            for (const auto& mf_data_file : header.m_fod) {
                if (!amrex::FileExists(data_dir + mf_data_file.m_name)) {
                    snapshot_error("missing MultiFab data file '" + data_dir + mf_data_file.m_name + "'");
                }
            }
        }
    };

    for (int lev = 0; lev < m_level_total; ++lev) {
        verify_mf_header(MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "ustar"), lev, 2);
        verify_mf_header(MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "wavg"), lev, 2);
        verify_mf_header(MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "temp_star"), lev, 1);
        verify_mf_header(MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "moist_star"), lev, 1);
        verify_mf_header(MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "sfc_tsurf_slot"), lev, 1);
        for (const auto &field : field_registry) {
            verify_mf_header(
                MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "_f_" + field.first), lev, 1);
        }
    }

    auto redistribute = [&] (MultiFab& dst, const MultiFab& src, int ncomp, int lev)
    {
        if (dst.boxArray() == src.boxArray() && dst.DistributionMap() == src.DistributionMap()) {
            MultiFab::Copy(dst, src, 0, 0, ncomp, ng);
            return;
        }
        dst.ParallelCopy(src, 0, 0, ncomp, ng, ng);
        dst.ParallelCopy(src, 0, 0, ncomp, IntVect(0), ng, m_slab_geoms[lev].periodicity());
    };

    for (int lev = 0; lev < m_level_total; lev++) {
        {
            MultiFab mf(saved_ba2d[lev],saved_dmap[lev],2,ng);
            VisMF::Read(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "ustar"));
            redistribute(*(u_scale[lev]),mf,2,lev);

            VisMF::Read(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "wavg"));
            allocate_weight_factors(lev);
            redistribute(*wavg[lev],mf,2,lev);
        }

        MultiFab mf(saved_ba2d[lev],saved_dmap[lev],1,ng);

        VisMF::Read(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "temp_star"));
        redistribute(*tstar_mf[lev],mf,1,lev);

        VisMF::Read(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "moist_star"));
        redistribute(*moisture_scale[lev],mf,1,lev);

        VisMF::Read(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "sfc_tsurf_slot"));
        redistribute(*temp_surf[lev],mf,1,lev);

        for (auto &field : field_registry) {
            VisMF::Read(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "_f_" + field.first));
            redistribute(*(fields[field.second.field_mf_index][lev]), mf, 1, lev);
        }
    }

    m_weights_current = saved_weights_updated;
    m_fields_ready = saved_fields_are_valid;

    disable_temporary_field_maps();
    free_transient_surface_outputs();

    auto io_elapsed_time = amrex::second() - io_start_time;
    ParallelDescriptor::ReduceRealMax(io_elapsed_time,ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "    SurfaceCoupler Checkpoint load time = " << io_elapsed_time << " seconds." << '\n';
}
