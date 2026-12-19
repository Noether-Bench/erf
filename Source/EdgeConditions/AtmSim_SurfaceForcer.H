#ifndef ATMSIM_SURFACEMODEL_H
#define ATMSIM_SURFACEMODEL_H

#include "AMReX_Geometry.H"
#include "AMReX_ParmParse.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_IntVect.H"
#include "AMReX_MFIter.H"
#include "AMReX_MultiFab.H"
#include "AMReX_FillPatchUtil.H"
#include "AMReX_GpuLaunch.H"

#include <numeric>

#include <AtmSim_Constants.H>
#include <AtmSim_StateData.H>
#include <ATMSIM_SurfaceKindInterp.H>

enum SurfaceSourceKind { NATURAL_SURFACE = 0, BUILT_UP = 1};

enum class SurfaceSourceMode { None, LandAlone, UrbanAlone, Both };

struct SurfaceFluxBundle {
    amrex::Array4<const amrex::Real> stress13_mf;
    amrex::Array4<const amrex::Real> stress23_mf;
    amrex::Array4<const amrex::Real> t_flux_slot;
    amrex::Array4<const amrex::Real> vapor_sfc_flux;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool valid (int i, int j) const noexcept
    {
        return t_flux_slot && vapor_sfc_flux && stress13_mf && stress23_mf &&
               is_valid_land_value(t_flux_slot(i,j,0)) &&
               is_valid_land_value(vapor_sfc_flux(i,j,0)) &&
               is_valid_land_value(stress13_mf (i,j,0)) &&
               is_valid_land_value(stress23_mf (i,j,0));
    }
};

class SurfaceCoupler
{
public:

    explicit SurfaceCoupler (int nlevs,
                           const amrex::Vector<amrex::BoxArray> &ba,
                           const amrex::Vector<amrex::Geometry> &geom,
                           const amrex::Vector<amrex::DistributionMapping> &dm,
                           const SolverSettings & ,
                           amrex::Vector<amrex::Vector<std::unique_ptr<amrex::iMultiFab>>>&  )
        : m_level_total(nlevs), m_ba(ba), m_geom(geom), m_dmap(dm) {

        grow_level_storage(m_level_total);
        m_output_fields_declared = {false, false};

        land_field_list = amrex::Vector<int>(5, -1);
        urban_field_list = amrex::Vector<int>(5, -1);
    }

    void setup_level (int lev, const amrex::BoxArray &ba, const amrex::Geometry &geom, const amrex::DistributionMapping &dm, const amrex::Vector<std::unique_ptr<amrex::iMultiFab>>& land_flag_lev, const amrex::Vector <amrex::BCRec> &domain_bc_records, const amrex::Vector<amrex::IntVect> &refRatio)
    {
        if (lev >= m_level_total) { grow_level_storage(lev+1); }

        m_ba[lev] = ba;
        m_geom[lev] = geom;
        m_dmap[lev] = dm;

        amrex::BoxList bl2d = ba.boxList();
        for (auto& b : bl2d) {
            b.setRange(2, 0);
        }
        m_plane_boxarray[lev] = amrex::BoxArray(std::move(bl2d));

        amrex::RealBox slab_domain = geom.ProbDomain();
        slab_domain.setHi(2, geom.CellSize(2));
        m_slab_geoms[lev].define(makeSlab(m_geom[lev].Domain(), 2, 0), slab_domain, geom.Coord(), geom.isPeriodic());

        m_land_mask[lev] = land_flag_lev[0].get();

        weighted_land_store_lev[lev].clear();
        weighted_urban_store_lev[lev].clear();

        u_scale[lev].reset();
        tstar_mf[lev].reset();
        moisture_scale[lev].reset();
        temp_surf[lev].reset();
        wavg[lev].reset();
        if (m_surf_outputs_wanted[lev]) {
            allocate_surface_outputs(lev);
        }
        m_source_mode[lev] = SurfaceSourceMode::None;

        for (int field = 0; field < static_cast<int>(fields.size()); ++field) {
            fields[field][lev].reset();
        }
        for (const auto& entry : field_registry) {
            if (entry.second.active) {
                enable_field_map(entry.first, entry.second.persistent_user);
            }
        }
        for (auto& entry : radiation_input_registry) {
            entry.second.weighted[lev].reset();
        }

        rad_channels[lev].clear();
        radiation_output_fields[lev].clear();

        if (lev > 0) {
            amrex::Vector<FineCoarseTransfer> transfers;
            if (u_scale[lev] != nullptr && u_scale[lev-1] != nullptr) {
                transfers.push_back({u_scale[lev].get(), u_scale[lev-1].get(), 2});
                transfers.push_back({tstar_mf[lev].get(), tstar_mf[lev-1].get(), 1});
                transfers.push_back({moisture_scale[lev].get(), moisture_scale[lev-1].get(), 1});
                transfers.push_back({temp_surf[lev].get(), temp_surf[lev-1].get(), 1});
            }
            for (int field = 0; field < static_cast<int>(fields.size()); ++field) {
                if (fields[field][lev] == nullptr || fields[field][lev-1] == nullptr) { continue; }
                transfers.push_back({fields[field][lev].get(), fields[field][lev-1].get(), 1});
            }
            if (!transfers.empty()) {
                fill_fields_from_coarse(lev, transfers, domain_bc_records[BoundaryFieldIds::state_bc],
                                                  refRatio[lev-1]);
            }
        }
    }

    void clear_level (int lev)
    {
        if (lev < 0 || lev >= m_level_total) { return; }
        grow_level_storage(lev);
    }

    void set_source_data (const int lev, const amrex::Vector<amrex::MultiFab*> surface_input_fields, const amrex::Vector<std::string>& input_field_names, SurfaceSourceKind type)
    {
        if (type == SurfaceSourceKind::NATURAL_SURFACE) {
            land_store_lev[lev].resize(surface_input_fields.size());
            weighted_land_store_lev[lev].clear();
            weighted_land_store_lev[lev].resize(surface_input_fields.size());
            if (lev == 0) {
                m_land_labels.resize(surface_input_fields.size());
                AMREX_ALWAYS_ASSERT(input_field_names.size() == surface_input_fields.size());
                for (int i = 0; i < static_cast<int>(input_field_names.size()); ++i) {
                    m_land_labels[i] = input_field_names[i];
                }
            }

            for (int i = 0; i < static_cast<int>(land_store_lev[lev].size()); ++i) {
                AMREX_ALWAYS_ASSERT(surface_input_fields[i]);
                land_store_lev[lev][i] = surface_input_fields[i];
            }
            m_land_active = true;
            refresh_source_mode(lev);
            for (auto& level_list : rad_channels) { level_list.clear(); }
            for (auto& level_list : radiation_output_fields) { level_list.clear(); }
            for (auto& entry : radiation_input_registry) {
                if (lev < static_cast<int>(entry.second.weighted.size())) {
                    entry.second.weighted[lev].reset();
                }
            }
        } else if (type == SurfaceSourceKind::BUILT_UP) {
            urban_store_lev[lev].resize(surface_input_fields.size());
            weighted_urban_store_lev[lev].clear();
            weighted_urban_store_lev[lev].resize(surface_input_fields.size());
            if (lev == 0) {
                m_urban_labels.resize(surface_input_fields.size());
                AMREX_ALWAYS_ASSERT(input_field_names.size() == surface_input_fields.size());
                for (int i = 0; i < static_cast<int>(input_field_names.size()); ++i) {
                    m_urban_labels[i] = input_field_names[i];
                }
            }
            for (int i = 0; i < static_cast<int>(urban_store_lev[lev].size()); ++i) {
                AMREX_ALWAYS_ASSERT(surface_input_fields[i]);
                urban_store_lev[lev][i] = surface_input_fields[i];
            }
            m_urban_active = true;
            refresh_source_mode(lev);
            for (auto& level_list : rad_channels) { level_list.clear(); }
            for (auto& level_list : radiation_output_fields) { level_list.clear(); }
            for (auto& entry : radiation_input_registry) {
                if (lev < static_cast<int>(entry.second.weighted.size())) {
                    entry.second.weighted[lev].reset();
                }
            }
        }
    }

    void set_source_fluxes (const int lev, const amrex::Vector<amrex::MultiFab*> source_fluxes,
                           const amrex::Vector<std::string>& flux_labels, SurfaceSourceKind type)
    {
        amrex::Vector<amrex::MultiFab*>* surface_input_fields = nullptr;
        amrex::Vector<std::string>* label_list = nullptr;

        if (type == SurfaceSourceKind::NATURAL_SURFACE) {
            surface_input_fields = &land_store_lev[lev];
            label_list = &m_land_labels;
        } else if (type == SurfaceSourceKind::BUILT_UP) {
            surface_input_fields = &urban_store_lev[lev];
            label_list = &m_urban_labels;
        }

        AMREX_ALWAYS_ASSERT(surface_input_fields != nullptr);
        AMREX_ALWAYS_ASSERT(label_list != nullptr);
        AMREX_ALWAYS_ASSERT(flux_labels.size() == source_fluxes.size());

        const int data_size = static_cast<int>(surface_input_fields->size());
        surface_input_fields->resize(data_size + static_cast<int>(source_fluxes.size()));
        if (lev == 0) {
            label_list->resize(data_size + static_cast<int>(source_fluxes.size()));
        }

        for (int i = 0; i < static_cast<int>(source_fluxes.size()); ++i) {
            AMREX_ALWAYS_ASSERT(source_fluxes[i]);
            (*surface_input_fields)[data_size + i] = source_fluxes[i];
            if (lev == 0) {
                (*label_list)[data_size + i] = flux_labels[i];
            }
        }
    }

    void set_source_fields (SurfaceSourceKind type, const amrex::Vector<int> &field_slots, const bool export_as_flux = true)
    {
        const int active_field_count = static_cast<int>(field_slots.size());
        if (!export_as_flux) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(active_field_count >= 4, "Must have at least four fields to average (ustar, temp_star, moist_star, sfc_tsurf_slot)");
        } else {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(active_field_count >= 5, "Must have at least five fields to average (u-stress, v-stress, hfx, qfx, sfc_tsurf_slot)");
        }

        if (!m_exports_fluxes_fixed) {
            m_exports_fluxes = export_as_flux;
            m_exports_fluxes_fixed = true;
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(export_as_flux == m_exports_fluxes,
            "All registered surface models must export either fluxes or u*/t*/q*, not a mix");

        const int registered_count = (type == SurfaceSourceKind::NATURAL_SURFACE)
            ? static_cast<int>(m_land_labels.size())
            : static_cast<int>(m_urban_labels.size());
        for (const int field : field_slots) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                field == -1 || (field >= 0 && field < registered_count),
                "Model field index must be -1 or within the registered provider data range");
        }

        if (type == SurfaceSourceKind::NATURAL_SURFACE) {
            land_field_list = amrex::Vector<int>(field_slots);
            m_output_fields_declared[SurfaceSourceKind::NATURAL_SURFACE] = true;
            for (auto& level_list : weighted_land_store_lev) {
                level_list.clear();
            }
        } else if (type == SurfaceSourceKind::BUILT_UP) {
            urban_field_list = amrex::Vector<int>(field_slots);
            m_output_fields_declared[SurfaceSourceKind::BUILT_UP] = true;
            for (auto& level_list : weighted_urban_store_lev) {
                level_list.clear();
            }
        }
    }

    void blend_fields_by_weight (int lev, const amrex::MultiFab *land_store,
                               amrex::MultiFab *land_scaled_out,
                               const amrex::MultiFab *urban_store,
                               amrex::MultiFab *urban_scaled_out);

    void compute_blend_weights (int lev, amrex::MultiFab* const urban_fraction,
                                   bool refresh_derived = true);

    bool exports_fluxes () { return m_exports_fluxes; }

    void want_surf_outputs (const bool persistent = true)
    {
        m_surf_outputs_enabled = m_surf_outputs_enabled || persistent;
        for (int lev = 0; lev < m_level_total; ++lev) {
            m_surf_outputs_wanted[lev] = true;
            allocate_surface_outputs(lev);
        }
    }

    void want_sfc_layer_outputs ()
    {
        m_sfc_layer_outputs_enabled = true;
        for (int lev = 0; lev < m_level_total; ++lev) {
            if (m_source_mode[lev] == SurfaceSourceMode::Both) {
                m_surf_outputs_wanted[lev] = true;
                allocate_surface_outputs(lev);
            }
        }
    }

    void mark_fields_ready () { m_fields_ready = true; }

    bool surf_fields_ready () const { return m_fields_ready; }

    amrex::MultiFab* fetch_friction_velocity (const int& lev) {
        return u_scale[lev].get();
    }

    amrex::MultiFab* fetch_temperature_scale (const int& lev) {
        return tstar_mf[lev].get();
    }

    amrex::MultiFab* fetch_moisture_scale (const int& lev) {
        return moisture_scale[lev].get();
    }

    amrex::MultiFab* fetch_surface_temperature (const int& lev) {
        return temp_surf[lev].get();
    }

    SurfaceFluxBundle fetch_flux_bundle (const int lev, const amrex::MFIter& mfi) const
    {
        AMREX_ALWAYS_ASSERT(m_exports_fluxes);

        const SurfaceSourceMode mode = m_source_mode[lev];
        if (mode == SurfaceSourceMode::Both) {
            AMREX_ALWAYS_ASSERT(u_scale[lev] != nullptr);
            AMREX_ALWAYS_ASSERT(tstar_mf[lev] != nullptr);
            AMREX_ALWAYS_ASSERT(moisture_scale[lev] != nullptr);
            return {u_scale[lev]->const_array(mfi, 0),
                    u_scale[lev]->const_array(mfi, 1),
                    tstar_mf[lev]->const_array(mfi),
                    moisture_scale[lev]->const_array(mfi)};
        }

        const auto& active_source_fields = (mode == SurfaceSourceMode::LandAlone)
            ? land_field_list : urban_field_list;
        const auto& active_source_data = (mode == SurfaceSourceMode::LandAlone)
            ? land_store_lev[lev] : urban_store_lev[lev];
        auto active_source_array_at = [&] (const int field) -> amrex::Array4<const amrex::Real> {
            if (field >= static_cast<int>(active_source_fields.size())) {
                return {};
            }
            const int index = active_source_fields[field];
            if (index < 0 || index >= static_cast<int>(active_source_data.size()) ||
                active_source_data[index] == nullptr) {
                return {};
            }
            return active_source_data[index]->const_array(mfi);
        };

        return {active_source_array_at(0), active_source_array_at(1),
                active_source_array_at(2), active_source_array_at(3)};
    }

    const amrex::MultiFab* fetch_weighted_source_data (const int lev,
                                                    SurfaceSourceKind type,
                                                    const int field_slot) const {
        const SurfaceSourceMode mode = m_source_mode[lev];
        const bool single_active_source =
            (mode == SurfaceSourceMode::LandAlone && type == SurfaceSourceKind::NATURAL_SURFACE) ||
            (mode == SurfaceSourceMode::UrbanAlone && type == SurfaceSourceKind::BUILT_UP);
        if (single_active_source) {
            const auto& selected = (type == SurfaceSourceKind::NATURAL_SURFACE)
                ? land_field_list : urban_field_list;
            const int output_start_slot = m_exports_fluxes ? 5 : 4;
            bool is_weight_scaled = false;
            for (int field = output_start_slot;
                 field < static_cast<int>(selected.size()); ++field) {
                if (selected[field] == field_slot) {
                    is_weight_scaled = true;
                    break;
                }
            }
            if (!is_weight_scaled) {
                return nullptr;
            }

            const auto& source = (type == SurfaceSourceKind::NATURAL_SURFACE)
                ? land_store_lev[lev] : urban_store_lev[lev];
            if (field_slot < 0 || field_slot >= static_cast<int>(source.size())) {
                return nullptr;
            }
            return source[field_slot];
        }

        const auto& weighted = (type == SurfaceSourceKind::NATURAL_SURFACE)
            ? weighted_land_store_lev[lev] : weighted_urban_store_lev[lev];
        if (field_slot < 0 || field_slot >= static_cast<int>(weighted.size())) {
            return nullptr;
        }
        return weighted[field_slot].get();
    }

    amrex::MultiFab* fetch_weight_factors (const int &lev) {
        allocate_weight_factors(lev);
        return wavg[lev].get();
    }

    void enable_all_field_maps (const bool persistent = true);

    void dump_plotfile (const int &last_level, const amrex::Real &time, const std::string &plotfile_stem, const amrex::Vector<int> &level_steps, const amrex::Vector<amrex::IntVect> &ref_ratio);

    void declare_field_map (std::string name, const std::pair<int, int> &land_urban_map, bool fill_boundary=false);

    void declare_field_map (std::string name, amrex::Vector<amrex::MultiFab*> &land_lev_mf, amrex::Vector<amrex::MultiFab*> &urban_lev_mf, bool fill_boundary=false);

    void bind_field_map_pointers (const std::string& name, int lev,
                                 amrex::MultiFab* land_field_mf, amrex::MultiFab* urban_field_mf);

    void declare_radiation_input (const std::string& name,
                                   const std::pair<int, int>& land_urban_map);

    void declare_radiation_inputs (
        const std::unordered_map<std::string, std::pair<int, int>>& input_bindings);

    void declare_radiation_output (const std::string& name,
                                    const std::pair<int, int>& land_urban_map);

    void declare_radiation_outputs (
        const std::unordered_map<std::string, std::pair<int, int>>& output_bindings);

    amrex::MultiFab* lookup_field (const std::string &name, int lev = 0) {
        if (auto field = field_registry.find(name); field != field_registry.end()) {
            enable_field_map(name);
            return fields[field->second.field_mf_index][lev].get();
        } else {
            return nullptr;
        }
    }

    const amrex::Vector<const amrex::MultiFab*> fetch_radiation_channels (int lev = 0) {
        if (rad_channels[lev].size() == 0) {
            gather_radiation_channels(lev);
        }
        return rad_channels[lev];
    }

    const amrex::Vector<amrex::MultiFab*> fetch_radiation_output_fields (int lev = 0);

    amrex::MultiFab* fetch_radiation_output_field (int lev, const std::string& name);

    void scatter_radiation_outputs (int lev);

    void scatter_radiation_output (int lev, int output_slot);

    static void GotoNextLine (std::istream& is);

    void SaveSnapshot (const std::string &checkpointname);

    void RestoreSnapshot (const std::string &checkpointname);

    void verify_radiation_output_layout (int lev, const amrex::MultiFab* mf) const;

    void compute_plain_mean (int lev, amrex::MultiFab* const urban_fraction);

    void gather_radiation_channels (int lev) {
        amrex::Print() << "  --- building radiativetransfer field list" << std::endl;

        for (int li = 0; li < static_cast<int>(radiation_names.size()); ++li) {
            amrex::Print() << "    - Checking for radiativetransfer variable '" << radiation_names[li] << "'" << std::endl;

            amrex::MultiFab* mf = nullptr;
            auto rad_entry_iter = radiation_input_registry.find(radiation_names[li]);
            if (rad_entry_iter != radiation_input_registry.end()) {
                const int land_slot = rad_entry_iter->second.map.first;
                const int urban_slot = rad_entry_iter->second.map.second;
                const SurfaceSourceMode mode = m_source_mode[lev];
                const bool land_source_used = mode == SurfaceSourceMode::LandAlone ||
                                      mode == SurfaceSourceMode::Both;
                const bool urban_switch = mode == SurfaceSourceMode::UrbanAlone ||
                                       mode == SurfaceSourceMode::Both;
                const bool land_usable = land_source_used && land_slot >= 0 &&
                    lev < static_cast<int>(land_store_lev.size()) &&
                    land_slot < static_cast<int>(land_store_lev[lev].size()) &&
                    land_store_lev[lev][land_slot] != nullptr;
                const bool urban_usable = urban_switch && urban_slot >= 0 &&
                    lev < static_cast<int>(urban_store_lev.size()) &&
                    urban_slot < static_cast<int>(urban_store_lev[lev].size()) &&
                    urban_store_lev[lev][urban_slot] != nullptr;
                if (land_usable && urban_usable) {
                    if (!rad_entry_iter->second.weighted[lev]) {
                        rad_entry_iter->second.weighted[lev] = std::make_unique<amrex::MultiFab>(
                            m_plane_boxarray[lev], m_dmap[lev], 1, amrex::IntVect(1,1,0));
                    }
                    auto& weighted = *rad_entry_iter->second.weighted[lev];
                    const auto& land = *land_store_lev[lev][land_slot];
                    const auto& urban_module = *urban_store_lev[lev][urban_slot];
                    for (amrex::MFIter mfi(weighted); mfi.isValid(); ++mfi) {
                        const amrex::Box bx = mfi.tilebox();
                        const auto weights = wavg[lev]->const_array(mfi);
                        const auto land_view = land.const_array(mfi);
                        const auto urban_view = urban_module.const_array(mfi);
                        const int land_cell = land.box(mfi.index()).bigEnd(2);
                        const int urban_bottom_k = urban_module.box(mfi.index()).smallEnd(2);
                        auto output = weighted.array(mfi);
                        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                            output(i,j,k) = land_view(i,j,land_cell) *
                                weights(i,j,0,SurfaceSourceKind::NATURAL_SURFACE) +
                                urban_view(i,j,urban_bottom_k) *
                                weights(i,j,0,SurfaceSourceKind::BUILT_UP);
                        });
                    }
                    weighted.FillBoundary(m_geom[lev].periodicity());
                    mf = rad_entry_iter->second.weighted[lev].get();
                } else if (land_usable) {
                    mf = land_store_lev[lev][land_slot];
                } else if (urban_usable) {
                    mf = urban_store_lev[lev][urban_slot];
                }
            }
            if (mf) {
                rad_channels[lev].push_back(mf);
            } else {
                amrex::Print() << "     - WARNING: did not find radiativetransfer variable, setting to null to use default CORRELATED_K value!" << std::endl;
                rad_channels[lev].push_back(nullptr);
            }
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            static_cast<int>(rad_channels[lev].size()) == static_cast<int>(radiation_names.size()),
            "Did not find all radiativetransfer fields");
    }

    void blend_model_fields (int lev, amrex::MultiFab* const  );

    void enable_field_map (const std::string& name, const bool persistent = true);

    void disable_temporary_field_maps ();

    bool has_mapping_for_index (int lev, SurfaceSourceKind type, int field_slot,
                          const amrex::MultiFab* mf) const;

    void scale_model_field (int lev, const amrex::MultiFab* source,
                             amrex::MultiFab* weighted, SurfaceSourceKind type);

    struct FineCoarseTransfer
    {
        amrex::MultiFab* fine;
        const amrex::MultiFab* crse;
        int ncomp;
    };

    void fill_fields_from_coarse (const int lev,
                                            const amrex::Vector<FineCoarseTransfer>& transfers,
                                            const amrex::BCRec& bc, const amrex::IntVect& ratio)
    {
        constexpr amrex::Real ok_mask_value     = 0.0;
        constexpr amrex::Real unset_mask_value = 1.0;

        const int field_count = std::accumulate(transfers.begin(), transfers.end(), 0,
                                                [](int n, const FineCoarseTransfer& t) { return n + t.ncomp; });

        const amrex::MultiFab& f0 = *transfers[0].fine;
        const amrex::MultiFab& c0 = *transfers[0].crse;
        amrex::MultiFab fine_packed(f0.boxArray(), f0.DistributionMap(), 2*field_count, f0.nGrowVect());
        amrex::MultiFab coarse_field_bundle(c0.boxArray(), c0.DistributionMap(), 2*field_count, c0.nGrowVect());
        int n0 = 0;
        for (const auto& t : transfers) {
            AMREX_ALWAYS_ASSERT(t.fine->boxArray() == f0.boxArray() &&
                                t.fine->DistributionMap() == f0.DistributionMap() &&
                                t.fine->nGrowVect() == f0.nGrowVect());
            AMREX_ALWAYS_ASSERT(t.crse->boxArray() == c0.boxArray() &&
                                t.crse->DistributionMap() == c0.DistributionMap() &&
                                t.crse->nGrowVect() == c0.nGrowVect());
            amrex::MultiFab::Copy(fine_packed, *t.fine, 0, n0, t.ncomp, f0.nGrowVect());
            amrex::MultiFab::Copy(coarse_field_bundle, *t.crse, 0, n0, t.ncomp, c0.nGrowVect());
            n0 += t.ncomp;
        }

        coarse_field_bundle.FillBoundary(0, field_count, m_slab_geoms[lev-1].periodicity());
        for (amrex::MFIter mfi(coarse_field_bundle, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto p = coarse_field_bundle.array(mfi);
            amrex::ParallelFor(mfi.growntilebox(), field_count,
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                p(i,j,k,field_count+n) = is_valid_land_value(p(i,j,k,n)) ? ok_mask_value : unset_mask_value;
            });
        }
        fine_packed.setVal(ok_mask_value, field_count, field_count, f0.nGrowVect());

        amrex::IntVect ratio_2d = ratio;
        ratio_2d[2] = 1;
        interp_by_kind_packed(fine_packed, coarse_field_bundle, field_count, m_slab_geoms[lev-1], m_slab_geoms[lev], ratio_2d,
                              bc);

        for (amrex::MFIter mfi(fine_packed, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto p = fine_packed.array(mfi);
            amrex::ParallelFor(mfi.growntilebox(), field_count,
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                if (p(i,j,k,field_count+n) != ok_mask_value) { p(i,j,k,n) = landsurf_missing; }
            });
        }

        n0 = 0;
        for (const auto& t : transfers) {
            amrex::MultiFab::Copy(*t.fine, fine_packed, n0, 0, t.ncomp, f0.nGrowVect());
            n0 += t.ncomp;
        }
    }

private:

    void grow_level_storage (int nlevs)
    {
        m_level_total = nlevs;

        u_scale.resize(m_level_total);
        tstar_mf.resize(m_level_total);
        moisture_scale.resize(m_level_total);
        temp_surf.resize(m_level_total);

        wavg.resize(m_level_total);
        m_source_mode.resize(m_level_total, SurfaceSourceMode::None);

        m_dmap.resize(m_level_total);
        m_ba.resize(m_level_total);
        m_plane_boxarray.resize(m_level_total);
        m_geom.resize(m_level_total);
        m_slab_geoms.resize(m_level_total);
        m_land_mask.resize(m_level_total);

        urban_cover_lev.resize(m_level_total);
        land_store_lev.resize(m_level_total);
        urban_store_lev.resize(m_level_total);
        weighted_land_store_lev.resize(m_level_total);
        weighted_urban_store_lev.resize(m_level_total);

        rad_channels.resize(m_level_total);
        radiation_output_fields.resize(m_level_total);
        m_surf_outputs_wanted.resize(m_level_total, m_surf_outputs_enabled);
        m_previous_urban_frac.resize(m_level_total, nullptr);

        for (auto& level_field_table : fields) { level_field_table.resize(m_level_total); }
        for (auto& entry : field_registry) {
            entry.second.land_data_ptr.resize(m_level_total, nullptr);
            entry.second.urban_ptrs.resize(m_level_total, nullptr);
        }
        for (auto& entry : radiation_input_registry) { entry.second.weighted.resize(m_level_total); }
    }

    void refresh_source_mode (const int lev)
    {
        const bool land_present = !land_store_lev[lev].empty();
        const bool urban_present = !urban_store_lev[lev].empty();
        if (land_present && urban_present) {
            m_source_mode[lev] = SurfaceSourceMode::Both;
            allocate_weight_factors(lev);
            if (m_sfc_layer_outputs_enabled) {
                m_surf_outputs_wanted[lev] = true;
                allocate_surface_outputs(lev);
            }
        } else if (land_present) {
            m_source_mode[lev] = SurfaceSourceMode::LandAlone;
            wavg[lev].reset();
        } else if (urban_present) {
            m_source_mode[lev] = SurfaceSourceMode::UrbanAlone;
            wavg[lev].reset();
        } else {
            m_source_mode[lev] = SurfaceSourceMode::None;
        }
    }

    void allocate_weight_factors (const int lev)
    {
        if (wavg[lev] != nullptr) { return; }

        const amrex::IntVect ng(1,1,0);
        wavg[lev] = std::make_unique<amrex::MultiFab>(m_plane_boxarray[lev], m_dmap[lev], 2, ng);
        const SurfaceSourceMode mode = m_source_mode[lev];
        wavg[lev]->setVal(mode != SurfaceSourceMode::UrbanAlone ? 1.0 : 0.0,
                          SurfaceSourceKind::NATURAL_SURFACE, 1, 0);
        wavg[lev]->setVal(mode == SurfaceSourceMode::UrbanAlone ? 1.0 : 0.0,
                          SurfaceSourceKind::BUILT_UP, 1, 0);
    }

    void allocate_surface_outputs (const int lev)
    {
        if (u_scale[lev] != nullptr) { return; }

        const amrex::IntVect ng(1,1,0);
        u_scale[lev] = std::make_unique<amrex::MultiFab>(m_plane_boxarray[lev], m_dmap[lev], 2, ng);
        tstar_mf[lev] = std::make_unique<amrex::MultiFab>(m_plane_boxarray[lev], m_dmap[lev], 1, ng);
        moisture_scale[lev] = std::make_unique<amrex::MultiFab>(m_plane_boxarray[lev], m_dmap[lev], 1, ng);
        temp_surf[lev] = std::make_unique<amrex::MultiFab>(m_plane_boxarray[lev], m_dmap[lev], 1, ng);
        u_scale[lev]->setVal(landsurf_missing);
        tstar_mf[lev]->setVal(landsurf_missing);
        moisture_scale[lev]->setVal(landsurf_missing);
        temp_surf[lev]->setVal(300.0);
    }

    void free_transient_surface_outputs ()
    {
        if (m_surf_outputs_enabled) { return; }
        for (int lev = 0; lev < m_level_total; ++lev) {
            if (m_sfc_layer_outputs_enabled &&
                m_source_mode[lev] == SurfaceSourceMode::Both) {
                continue;
            }
            m_surf_outputs_wanted[lev] = false;
            u_scale[lev].reset();
            tstar_mf[lev].reset();
            moisture_scale[lev].reset();
            temp_surf[lev].reset();
        }
    }

    int m_level_total;

    bool m_urban_active = false;
    bool m_land_active = false;

    bool m_exports_fluxes = true;
    bool m_exports_fluxes_fixed = false;
    amrex::GpuArray<bool, 2> m_output_fields_declared{{false, false}};

    bool m_fields_ready = false;

    bool m_weights_current = false;

    amrex::Vector<SurfaceSourceMode> m_source_mode;

    amrex::Vector<amrex::BoxArray> m_ba;
    amrex::Vector<amrex::BoxArray> m_plane_boxarray;
    amrex::Vector<amrex::Geometry> m_geom;
    amrex::Vector<amrex::DistributionMapping> m_dmap;

    amrex::Vector<amrex::Geometry> m_slab_geoms;
    amrex::Vector<amrex::iMultiFab*> m_land_mask;

    amrex::Vector<amrex::MultiFab*>  urban_cover_lev;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>>  land_store_lev;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>>  urban_store_lev;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> weighted_land_store_lev;
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> weighted_urban_store_lev;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> u_scale;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> tstar_mf;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> moisture_scale;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> temp_surf;

    amrex::Vector<int> m_surf_outputs_wanted;
    bool m_surf_outputs_enabled = false;
    bool m_sfc_layer_outputs_enabled = false;
    amrex::Vector<amrex::MultiFab*> m_previous_urban_frac;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> wavg;

    amrex::Vector<int> land_field_list;
    amrex::Vector<int> urban_field_list;

    inline static const std::vector<std::string> radiation_names = {"skin_tmp_fab", "chosen_emissivity", "albedo_vis", "albedo_nir", "albedo_vis_diff", "albedo_nir_diff"};

    struct Field {
        std::pair<int, int> map;
        amrex::Vector<amrex::MultiFab*> land_data_ptr;
        amrex::Vector<amrex::MultiFab*> urban_ptrs;
        int field_mf_index;
        bool refresh_boundary_flag;
        bool active = false;
        bool persistent_user = false;
    };
    amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>> fields;
    std::unordered_map<std::string, Field> field_registry;

    amrex::Vector<std::string> m_land_labels;
    amrex::Vector<std::string> m_urban_labels;

    amrex::Vector<amrex::Vector<const amrex::MultiFab*>> rad_channels;
    amrex::Vector<amrex::Vector<amrex::MultiFab*>> radiation_output_fields;

    inline static const std::vector<std::string> rad_out_keys = {
        "zenith_cosine_dst", "sw_flux_down", "sw_flux_dn_dir_vis",
        "sw_flux_dn_dir_nir", "sw_flux_dn_dif_vis", "sw_flux_dn_dif_nir",
        "lw_flux_down"};

    struct RadiationChannel {
        std::pair<int, int> map;
        amrex::Vector<std::unique_ptr<amrex::MultiFab>> weighted;
    };
    std::unordered_map<std::string, RadiationChannel> radiation_input_registry;
    std::unordered_map<std::string, RadiationChannel> radiation_output_registry;

    inline static const std::vector<std::string> output_var_names = {
        "uflux",
        "vflux",
        "hfx",
        "qfx",
        "skin_tmp_fab",
    };
};

#endif
