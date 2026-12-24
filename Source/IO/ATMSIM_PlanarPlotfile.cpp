#include "ATMSIM.H"
#include "AtmSim_Plotfile2DCatalog.H"
#include "ATMSIM_SurfaceWetness.H"
#include "AtmSim_Plotfile2DFill.H"
#include "ATMSIM_Snapshot2DMetadata.H"
#include "ATMSIM_Snapshot2DInterpolator.H"
#include "ATMSIM_Diag2DPrecip.H"
#include "AtmSim_Plotfile2DWaterPath.H"
#include "ATMSIM_Snapshot2DCloudOptics.H"
#include "ATMSIM_Snapshot2DCloudyPBL.H"
#include "ATMSIM_DatasetPlotFile.H"
#include "AtmSim_LsmSourceGitHash.H"
#include "AtmSim_Plotfile2DUtils.H"
#include "WriteStepOutputs/ATMSIM_ScreenLevelDiagnostics.H"
#include "AtmSim_EpochTime.H"
#include "AtmSim_LatLonMap.H"
#include "AtmSim_PlanarBoundary.H"
#include "ATMSIM_SourceTermHeaders.H"
#include "ATMSIM_RadarReflectivity.H"
#include "ATMSIM_SurfacePressure.H"
#include "ATMSIM_SkinTemperature.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_Utils.H"
#include <AMReX_buildInfo.H>
#include "WriteStepOutputs/ATMSIM_MslPressure.H"

using namespace amrex;

namespace
{


std::string make_planar_plotfile_name (int which,
                                   int plot_index_step,
                                   const std::string& snap2d_prefix_1,
                                   const std::string& snap2d_prefix_2,
                                   int file_name_digits)
{
    if (which == 1) {
        return Concatenate(snap2d_prefix_1, plot_index_step, file_name_digits);
    }

    if (which == 2) {
        return Concatenate(snap2d_prefix_2, plot_index_step, file_name_digits);
    }

    Abort(plotfile_slab::describe_bad_stream_index(which));
    return {};
}

bool is_land_diagnostic (const plotfile_slab::DiagnosticSpec* descriptor) noexcept
{
    return descriptor && descriptor->category == plotfile_slab::DiagnosticGroup::LandModelHost;
}

bool is_low_level_diagnostic (const plotfile_slab::DiagnosticSpec* descriptor) noexcept
{
    return descriptor && descriptor->category == plotfile_slab::DiagnosticGroup::LowLevel;
}

Vector<Geometry> make_planar_geometries (const Vector<Geometry>& geom,
                                          int finest_level)
{
    Vector<Geometry> level_geometries(finest_level+1);

    Array<int,AMREX_SPACEDIM> is_per;
    is_per[0] = 0;
    is_per[1] = 0;
    is_per[2] = 0;
    if (geom[0].isPeriodic(0)) { is_per[0] = 1; }
    if (geom[0].isPeriodic(1)) { is_per[1] = 1; }

    int coord_sys = 0;

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        Box slab = makeSlab(geom[lev].Domain(), 2, 0);
        auto const slab_bottom_index = lbound(slab);
        auto const slab_top_index = ubound(slab);

        Real dz = geom[lev].CellSize(2);
        RealBox rb = geom[lev].ProbDomain();
        rb.setLo(2,  slab_bottom_index.z   * dz);
        rb.setHi(2, (slab_top_index.z+1) * dz);
        level_geometries[lev].define(slab, rb, coord_sys, is_per);
    }

    return level_geometries;
}

void warn_for_missing_planar_vars (const std::string& option_key,
                                        const Vector<std::string>& missing_names,
                                        const Vector<std::string>& plottable_names)
{
    if (missing_names.empty() || !ParallelDescriptor::IOProcessor()) {
        return;
    }

    for (const auto& name : missing_names) {
        Warning(plotfile_slab::unavailable_diag2d_message(option_key, name, plottable_names));
    }
}

}
void
ATMSIM::setSlabVariables (const std::string& plot_var_str, Vector<std::string>& plot_var_list)
{
    ParmParse pp(input_namespace);

    if (!pp.contains(plot_var_str.c_str())) {
        plot_var_list.clear();
        return;
    }

    Vector<std::string> requested_output_names;
    std::string nm;
    const int nPltVars = pp.countval(plot_var_str.c_str());
    for (int i = 0; i < nPltVars; ++i) {
        pp.get(plot_var_str.c_str(), nm, i);
        requested_output_names.push_back(nm);
    }

    const bool has_sfc_layer_model =
        (physical_bc_kind[Orientation::zlo()] == ATMSIM_BC::sfc_layer) || eb_sfc_layer_on();
    const auto lsm_active_field_names = lsm.List_FieldNames();
    const auto plottable_names = plotfile_slab::offered_diag_names(solveConfig,
                                                                         has_sfc_layer_model,
                                                                         lsm_active_field_names);

    const auto selection = plotfile_slab::pick_requested_diag2d_vars(requested_output_names,
                                                                        plottable_names);
    plot_var_list = selection.accepted;

    warn_for_missing_planar_vars(plotfile_slab::label_diag2d_param(input_namespace, plot_var_str),
                                      selection.unavailable, plottable_names);
}

void
ATMSIM::collect_surface_fluxes (int lev,
                           const MultiFab*& sens_flux_out,
                           const MultiFab*& evap_flux_ptr) const
{
    sens_flux_out = subfilter_hfx3_lev[lev].get();
    evap_flux_ptr = subfilter_q1fx3_lev[lev].get();
    const ClosureDriver* native_pbl = shoc_level_drivers[lev].get();
    const bool native_pbl_owns_scalar_fluxes =
        native_pbl && native_pbl->owns_scalar_sfc_fluxes();
    const bool native_pbl_has_consumed_fluxes =
        native_pbl && native_pbl->has_used_surface_fluxes();
    if (plotfile_slab::shoc_flux_feeds_plot(
            native_pbl_owns_scalar_fluxes,
            native_pbl_has_consumed_fluxes,
            subfilter_hfx3_lev[lev] != nullptr)) {
        sens_flux_out = &native_pbl->used_sens_flux_diagnostics();
    }
    if (plotfile_slab::shoc_flux_feeds_plot(
            native_pbl_owns_scalar_fluxes,
            native_pbl_has_consumed_fluxes,
            subfilter_q1fx3_lev[lev] != nullptr)) {
        evap_flux_ptr = &native_pbl->used_latent_flux_diagnostics();
    }
}

void
ATMSIM::PopulatePlot2DVars (int lev,
                     const Vector<std::string>& plot_var_list,
                     const Vector<std::string>& varnames,
                     const Vector<plotfile_slab::Diag2DOutputDescriptor>& plot_field_specs,
                     MultiFab& mf_plot_target,
                     int dst_comp_count)
{
    if (nan_scan_enabled) {
        scan_negative_theta(vars_next[lev][Vars::cons]);
    }

    int plot_comp_cursor = 0;

    mf_plot_target.setVal(0.0);

    int klo = geom[lev].Domain().smallEnd(2);
    int khi = geom[lev].Domain().bigEnd(2);

    bool covers_full_z = true;
    bool starts_at_lowest_level = true;
    for (int ib = 0; ib < static_cast<int>(grids[lev].size()); ++ib) {
        if (grids[lev][ib].smallEnd(2) != klo) {
            starts_at_lowest_level = false;
        }
        if (grids[lev][ib].smallEnd(2) != klo || grids[lev][ib].bigEnd(2) != khi) {
            covers_full_z = false;
        }
    }
    Vector<std::unique_ptr<MultiFab>> planes;
    auto as_ground_plane = [&] (const MultiFab* src) -> const MultiFab* {
        if (covers_full_z || !src || !src->boxArray().CellEqual(grids[lev])) { return src; }
        planes.push_back(clone_ground_plane(*src, klo));
        return planes.back().get();
    };
    auto plane_above_column = [&] (const MultiFab* src) -> const MultiFab* {
        if (covers_full_z || !src) { return src; }
        BoxList bl;
        for (int ib = 0; ib < static_cast<int>(grids[lev].size()); ++ib) {
            Box b = grids[lev][ib];
            b.setRange(2, khi+1);
            bl.push_back(b);
        }
        planes.push_back(std::make_unique<MultiFab>(BoxArray(std::move(bl)), dmap[lev], src->nComp(), 0));
        planes.back()->setVal(-999);
        planes.back()->ParallelCopy(*src, 0, 0, src->nComp(), IntVect(0,0,1), IntVect(0));
        return planes.back().get();
    };
    const MultiFab* pbl_height_source = nullptr;
    const MultiFab* sensible_flux_source = nullptr;
    const MultiFab* moisture_flux_source = nullptr;
    collect_surface_fluxes(lev, sensible_flux_source, moisture_flux_source);
    const MultiFab* pbl_ustar_source = nullptr;
    const MultiFab* pbl_mo_len_source = nullptr;
    const MultiFab* pbl_wthv_source = nullptr;
    const ClosureDriver* native_pbl = shoc_level_drivers[lev].get();
    SurfaceBoundary* sfc_layer_model = m_SurfaceLayer[Orientation(Direction::z,Orientation::low)].get();
    if (native_pbl && native_pbl->provides_diag_fields()) {
        pbl_height_source = &native_pbl->bl_height_diag();
    }
    if (native_pbl && native_pbl->provides_diag_fields()) {
        pbl_ustar_source = &native_pbl->pbl_ustar_diagnostics();
        pbl_mo_len_source = &native_pbl->pbl_mo_len_diagnostics();
        pbl_wthv_source = &native_pbl->wthv_second_moment_diag();
    }
    bool pbl_height_per_column = false;
    if (!pbl_height_source && sfc_layer_model && sfc_layer_model->computes_bl_height()) {
        pbl_height_source = sfc_layer_model->find_pbl_depth(lev);
        pbl_height_per_column = true;
    }
    int pbl_height_comp = -1;
    pbl_height_source       = as_ground_plane(pbl_height_source);
    sensible_flux_source  = as_ground_plane(sensible_flux_source);
    moisture_flux_source = as_ground_plane(moisture_flux_source);
    pbl_ustar_source = as_ground_plane(pbl_ustar_source);
    pbl_mo_len_source  = as_ground_plane(pbl_mo_len_source);
    pbl_wthv_source  = as_ground_plane(pbl_wthv_source);

    if (containerIncludes(plot_var_list, "z_surf_val")) {
        const MultiFab* z_ground_mf = as_ground_plane(z_phys_nd[lev].get());
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& derived_out = mf_plot_target.array(mfi);
            const Array4<const Real>& z_nodal_arr = z_ground_mf->const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
               derived_out(i, j, k, plot_comp_cursor) = Compute_Height_OnFace(i, j, 0, z_nodal_arr);
            });
        }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "building_heights")) {
        const MultiFab* heights = lev < static_cast<int>(obstacle_top_heights.size()) ?
                                  obstacle_top_heights[lev].get() : nullptr;
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, heights, 0, -999, 0);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "is_land_field")) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& derived_out = mf_plot_target.array(mfi);
            const Array4<const int>& land_cell_mask_arr = land_flag_lev[lev][0]->const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
               derived_out(i, j, k, plot_comp_cursor) = static_cast<Real>(land_cell_mask_arr(i, j, 0));
            });
        }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "mapfac")) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& derived_out = mf_plot_target.array(mfi);
            const Array4<Real>& mf_m   = mapfac[lev][MapFactorField::m_x]->array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
               derived_out(i ,j ,k, plot_comp_cursor) = mf_m(i,j,0);
            });
        }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "north_mf")) {
        if (north_mf[lev]) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                const Array4<Real>& derived_out = mf_plot_target.array(mfi);
                const Array4<Real>& data   = north_mf[lev]->array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                   derived_out(i, j, k, plot_comp_cursor) = data(i,j,0);
                });
            }
        }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "lon_fields")) {
        if (lon_fields[lev]) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                const Array4<Real>& derived_out = mf_plot_target.array(mfi);
                const Array4<Real>& data   = lon_fields[lev]->array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                   derived_out(i, j, k, plot_comp_cursor) = data(i,j,0);
                });
            }
        } else {
            mf_plot_target.setVal(0.0,plot_comp_cursor,1,0);
        }

        plot_comp_cursor++;

    }

    if (containerIncludes(plot_var_list, "u_scale")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sfc_layer_model ? sfc_layer_model->get_u_scale(lev) : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "w_scale")) {
        const MultiFab* convective_velocity_source = (sfc_layer_model && sfc_layer_model->computes_w_scale())
                                      ? sfc_layer_model->get_w_scale(lev) : nullptr;
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, convective_velocity_source, 0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "tstar_mf")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sfc_layer_model ? sfc_layer_model->get_t_scale(lev) : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "moisture_scale")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sfc_layer_model ? sfc_layer_model->get_q_scale(lev) : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "MoLen")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sfc_layer_model ? sfc_layer_model->get_mo_len(lev) : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "bl_height")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, pbl_height_source, 0, -999);
        if (pbl_height_per_column) { pbl_height_comp = plot_comp_cursor; }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "temp_surf")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sfc_layer_model ? sfc_layer_model->get_surf_theta(lev) : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "surface_moisture")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sfc_layer_model ? sfc_layer_model->get_surf_q(lev) : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "z0")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sfc_layer_model ? sfc_layer_model->get_rough(lev) : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    {
        const bool want_wind_u_10m  = containerIncludes(plot_var_list, "u_10m");
        const bool want_wind_v_10m  = containerIncludes(plot_var_list, "v_10m");
        const bool want_wind_east_10m = containerIncludes(plot_var_list, "u_east_10m");
        const bool want_wind_north_10m = containerIncludes(plot_var_list, "v_north_10m");
        const int wind_u_10m_comp  = want_wind_u_10m  ? plot_comp_cursor++ : -1;
        const int wind_v_10m_comp  = want_wind_v_10m  ? plot_comp_cursor++ : -1;
        const int wind_east_10m_comp = want_wind_east_10m ? plot_comp_cursor++ : -1;
        const int wind_north_10m_comp = want_wind_north_10m ? plot_comp_cursor++ : -1;
        if (want_wind_u_10m || want_wind_v_10m || want_wind_east_10m || want_wind_north_10m) {
            screen_level_diagnostics::Wind10mInputs wind_10m_sources;
            wind_10m_sources.u_scale           = sfc_layer_model ? sfc_layer_model->get_u_scale(lev) : nullptr;
            wind_10m_sources.sfc_z0_height = sfc_layer_model ? sfc_layer_model->get_rough(lev)     : nullptr;
            wind_10m_sources.stability_length   = sfc_layer_model ? sfc_layer_model->get_mo_len(lev)   : nullptr;
            wind_10m_sources.stab_fns            = sfc_layer_model ? sfc_layer_model->stability_functions() : stability_funcs{};
            wind_10m_sources.xvel = as_ground_plane(&vars_next[lev][Vars::xvel]);
            wind_10m_sources.yvel = as_ground_plane(&vars_next[lev][Vars::yvel]);
            wind_10m_sources.surface_current_xcomp = sfc_layer_model ? sfc_layer_model->get_surface_drift(lev, 0) : nullptr;
            wind_10m_sources.surface_current_ycomp = sfc_layer_model ? sfc_layer_model->get_surface_drift(lev, 1) : nullptr;
            wind_10m_sources.klo  = klo;
            MultiFab cos_grid_rot_10m, sin_grid_rot_10m;
            const bool geo_position = (lev < static_cast<int>(north_mf.size())) &&
                                north_mf[lev] != nullptr && lon_fields[lev] != nullptr;
            if ((want_wind_east_10m || want_wind_north_10m) && geo_position) {
                cos_grid_rot_10m.define(ba2d[lev], dmap[lev], 1, 0);
                sin_grid_rot_10m.define(ba2d[lev], dmap[lev], 1, 0);
                fill_grid_angles(cos_grid_rot_10m, sin_grid_rot_10m, *north_mf[lev], *lon_fields[lev], geom[lev]);
                wind_10m_sources.grid_angle_cos = &cos_grid_rot_10m;
                wind_10m_sources.rot_sin_mf = &sin_grid_rot_10m;
            }
            screen_level_diagnostics::fill_wind_ref_height(mf_plot_target, wind_u_10m_comp, wind_v_10m_comp,
                                                    wind_east_10m_comp, wind_north_10m_comp, wind_10m_sources);
        }
    }

    if (containerIncludes(plot_var_list, "OLR")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, plane_above_column(rad_flux_mf[lev].get()), khi + 1, -999, 2);
        plot_comp_cursor++;
    }

    const Vector<std::pair<std::string, int>> relief_fields = {
        {"topographic_shadow", OrographicShade::ReliefBlocked},
        {"bldg_shadow", OrographicShade::ImmersedBlocked},
        {"terrain_direct_factor", OrographicShade::ReliefDirectFactor},
        {"building_direct_factor", OrographicShade::ImmersedDirectFactor},
        {"surface_direct_factor", OrographicShade::GroundDirectFactor},
        {"terrain_incidence", OrographicShade::SunCosine},
        {"unshaded_sw_flux_dn", OrographicShade::OpenSkySW},
        {"terrain_sw_flux_dn", OrographicShade::ReliefSW},
        {"building_sw_flux_dn", OrographicShade::ImmersedSW},
        {"surface_sw_flux_dn", OrographicShade::GroundSW}};
    for (const auto& [name, component] : relief_fields) {
        if (containerIncludes(plot_var_list, name)) {
            plotfile_slab::copy_component_or_value(mf_plot_target, plot_comp_cursor,
                terrain_shade_obj.diagnostics(lev), 0, -999, component);
            ++plot_comp_cursor;
        }
    }

    if (containerIncludes(plot_var_list, "ebal_t_sfc")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            land_relaxation_model.ebal_t_sfc(lev),
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ebal_q_sfc")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            land_relaxation_model.ebal_q_sfc(lev),
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ebal_hfx")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            land_relaxation_model.ebal_hfx(lev),
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ebal_lh")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            land_relaxation_model.ebal_lh(lev),
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "seb_ground_heat_flux")) {
        if (!land_relaxation_model.fill_soil_heat_flux(lev, mf_plot_target, plot_comp_cursor)) {
            plotfile_slab::set_component_value(mf_plot_target, plot_comp_cursor, -999);
        }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ebal_surface_heat_capacity")) {
        const MultiFab* footprint = (solveConfig.radiation_type == RadiationKind::BiStream)
                                  ? twostream_solver.immersed_footprint(lev) : nullptr;
        const iMultiFab* land_flag_map = (lev < static_cast<int>(land_flag_lev.size()) && !land_flag_lev[lev].empty())
                                   ? land_flag_lev[lev][0].get() : nullptr;
        if (!land_relaxation_model.fill_sfc_heat_capacity(lev, mf_plot_target, plot_comp_cursor, footprint, land_flag_map)) {
            plotfile_slab::set_component_value(mf_plot_target, plot_comp_cursor, -999);
        }
        plot_comp_cursor++;
    }

    for (const char* name : {"seb_moisture_c1", "ebal_ground_evap_share", "ebal_leaf_area_index"}) {
        if (!containerIncludes(plot_var_list, name)) { continue; }
        const MultiFab* footprint = (solveConfig.radiation_type == RadiationKind::BiStream)
                                  ? twostream_solver.immersed_footprint(lev) : nullptr;
        const iMultiFab* land_flag_map = (lev < static_cast<int>(land_flag_lev.size()) && !land_flag_lev[lev].empty())
                                   ? land_flag_lev[lev][0].get() : nullptr;
        const std::string n(name);
        const bool filled = (n == "seb_moisture_c1")
            ? land_relaxation_model.fill_moisture_coeff(lev, mf_plot_target, plot_comp_cursor, footprint, land_flag_map)
            : (n == "ebal_ground_evap_share")
            ? land_relaxation_model.fill_soil_evap_fraction(lev, mf_plot_target, plot_comp_cursor, footprint, land_flag_map)
            : land_relaxation_model.fill_canopy_lai(lev, mf_plot_target, plot_comp_cursor, footprint, land_flag_map);
        if (!filled) {
            plotfile_slab::set_component_value(mf_plot_target, plot_comp_cursor, -999);
        }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ebal_sw_net")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            land_relaxation_model.ebal_sw_net(lev),
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ibseb_ground_shadow")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            (solveConfig.radiation_type == RadiationKind::BiStream) ? twostream_solver.ground_occlusion(lev)
                                                                : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ebal_lw_net")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            land_relaxation_model.ebal_lw_net(lev),
            0, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "ibseb_ground_wall_view")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            (solveConfig.radiation_type == RadiationKind::BiStream) ? twostream_solver.ground_wall_view(lev)
                                                                : nullptr,
            0, -999);
        plot_comp_cursor++;
    }

    {
        const MultiFab* totals = land_relaxation_model.hydrology_accumulators(lev);
        const MultiFab* snow_swe_mass = land_relaxation_model.snow_swe_mass(lev);
        const MultiFab* snow_accumulators = land_relaxation_model.snow_accumulators(lev);
        const MultiFab* snow_state_field = land_relaxation_model.snow_state_field(lev);
        const MultiFab* soil_frozen_field = land_relaxation_model.soil_frozen_field(lev);
        const MultiFab* soil_frozen_accumulators = land_relaxation_model.soil_frozen_accumulators(lev);
        const MultiFab* humidity_in = land_relaxation_model.ebal_sfc_moisture_field(lev);
        const struct { const char* name; const MultiFab* src; int comp; } hydro_field_specs[] = {
            {"ebal_t_subsoil",         land_relaxation_model.ebal_t_subsoil(lev), 0},
            {"ebal_q_subsoil",         land_relaxation_model.ebal_q_subsoil(lev), 0},
            {"ebal_albedo",         land_relaxation_model.ebal_albedo(lev), 0},
            {"ebal_emissivity",     land_relaxation_model.ebal_emissivity(lev), 0},
            {"seb_rain_rate",      land_relaxation_model.hydrology_precip_rate(lev), 0},
            {"seb_rain_total",     totals, SoilRelaxHydrology::Hydrometeor},
            {"seb_runoff_total",   totals, SoilRelaxHydrology::OverlandFlow},
            {"seb_drainage_total", totals, SoilRelaxHydrology::Percolation},
            {"seb_deficit_total",  totals, SoilRelaxHydrology::WaterShortfall},
            {"seb_snow_swe",       snow_swe_mass, 0},
            {"seb_snowfall_total", snow_accumulators, RelaxSnow::SnowInput},
            {"seb_snow_sublimation_total", snow_accumulators, RelaxSnow::SnowToVapor},
            {"seb_snow_melt_total", snow_accumulators, RelaxSnow::MeltWater},
            {"seb_snow_density", snow_state_field, RelaxSnow::Density},
            {"ebal_snow_albedo", snow_state_field, RelaxSnow::Shortwave_refl},
            {"seb_soil_ice_sfc", soil_frozen_field, SoilIceState::Surface},
            {"seb_soil_ice_deep", soil_frozen_field, SoilIceState::Deep},
            {"seb_soil_freeze_sfc_total", soil_frozen_accumulators, SoilIceState::GroundFreeze},
            {"seb_soil_melt_sfc_total", soil_frozen_accumulators, SoilIceState::GroundMelt},
            {"seb_soil_freeze_deep_total", soil_frozen_accumulators, SoilIceState::SubsoilFreeze},
            {"seb_soil_melt_deep_total", soil_frozen_accumulators, SoilIceState::SubsoilMelt},
            {"seb_soil_factor", humidity_in, atmsim_surface_moisture::SoilMoistScale},
            {"seb_veg_fraction", humidity_in, atmsim_surface_moisture::VegCover},
            {"seb_canopy_resistance", humidity_in, atmsim_surface_moisture::CanopyStomatalBase},
            {"seb_soil_resistance", humidity_in, atmsim_surface_moisture::SoilEvapBarrier},
            {"seb_ground_rh", humidity_in, atmsim_surface_moisture::SoilSurfaceHumidity},
            {"seb_canopy_hs", humidity_in, atmsim_surface_moisture::VpdSensitivity},
            {"seb_sw_down", rrtmgp_lsm_obj.down(lev), RelaxRadForcing::SHORTWAVE_IN},
            {"seb_lw_down", rrtmgp_lsm_obj.down(lev), RelaxRadForcing::LONGWAVE_IN},
        };
        for (const auto& v : hydro_field_specs) {
            if (containerIncludes(plot_var_list, v.name)) {
                plotfile_slab::copy_component_or_value(mf_plot_target, plot_comp_cursor, v.src, 0, -999, v.comp);
                plot_comp_cursor++;
            }
        }
    }

    if (containerIncludes(plot_var_list, "sens_flux_out")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, sensible_flux_source, klo, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "evap_flux_ptr")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, moisture_flux_source, klo, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "surf_pres")) {
        const bool moisture_flag = (solveConfig.moist_physics_kind != MoistureScheme::None);
        const MultiFab* z_ground_mf = as_ground_plane(z_phys_nd[lev].get());
        fill_ground_pressure(mf_plot_target, plot_comp_cursor, *as_ground_plane(&vars_next[lev][Vars::cons]),
                              z_ground_mf, (z_ground_mf) ? z_surface_node[lev].get() : nullptr,
                              moisture_flag, geom[lev].CellSize(2), klo);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "sea_level_pressure")) {
        msl_pressure_diagnostics::fill_msl_pressure(
            mf_plot_target, plot_comp_cursor, *as_ground_plane(&vars_next[lev][Vars::cons]),
            *as_ground_plane(z_phys_nd[lev].get()), solveConfig.humid_indices.qv, klo);
        plot_comp_cursor++;
    }

    const auto rainfall_sources =
        micro ? micro->Get_SurfPrecipTallyPtrs(lev)
              : SfcPrecipAccumFields{};
    const auto chosen_precip_accum =
        plotfile_slab::pick_precip_accum_comps(varnames,
                                                                   rainfall_sources);
    if (chosen_precip_accum.n > 0) {
        plotfile_slab::write_precip_accum_fields(mf_plot_target,
                                                     rainfall_sources,
                                                     chosen_precip_accum,
                                                     klo);
    }

    if (containerIncludes(plot_var_list, "precip_total_accum"))   { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "precip_rain_accum"))    { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "precip_snow_accum"))    { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "precip_graupel_accum")) { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "precip_hail_accum"))    { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "precip_frozen_accum"))  { plot_comp_cursor++; }

    if (containerIncludes(plot_var_list, "integrated_qv")) {
        MultiFab mf_qv_int(mf_plot_target,make_alias,plot_comp_cursor,1);
        if (solveConfig.moist_physics_kind != MoistureScheme::None) {
            densWeightedColSum(lev, vars_next[lev][Vars::cons], RhoMoist1_comp, mf_qv_int, *jacobian_cc[lev]);
        } else {
            mf_qv_int.setVal(0.);
        }
        plot_comp_cursor++;
    }

    const auto chosen_condensate_paths =
        plotfile_slab::pick_condensate_path_comps(varnames, solveConfig);
    if (chosen_condensate_paths.n > 0) {
        plotfile_slab::fill_condensed_paths(mf_plot_target,
                                               vars_next[lev][Vars::cons],
                                               chosen_condensate_paths,
                                               geom[lev],
                                               *jacobian_cc[lev]);
        for (int n = 0; n < chosen_condensate_paths.n; ++n) {
            accumulate_column_sum(mf_plot_target, chosen_condensate_paths.dst_comp[n], 1);
        }
    }

    if (containerIncludes(plot_var_list, "integrated_qc")) { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "integrated_qi")) { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "integrated_qr")) { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "integrated_qs")) { plot_comp_cursor++; }
    if (containerIncludes(plot_var_list, "integrated_qg")) { plot_comp_cursor++; }

    const int cloud_opt_depth_comp = containerIncludes(plot_var_list, "cloud_optical_depth_sw")
        ? plot_comp_cursor++ : -1;
    const int cloud_reflectance_comp = containerIncludes(plot_var_list, "cloud_albedo_est")
        ? plot_comp_cursor++ : -1;
    if (cloud_opt_depth_comp >= 0 || cloud_reflectance_comp >= 0) {
        if (!optics_coefficients_logged) {
            plotfile_slab::report_cloud_optics_params(optics_coefficients);
            optics_coefficients_logged = true;
        }
        plotfile_slab::compute_cloud_optics(mf_plot_target, cloud_opt_depth_comp, cloud_reflectance_comp,
            vars_next[lev][Vars::cons], solveConfig.humid_indices,
            optics_coefficients, geom[lev], *jacobian_cc[lev]);
    }

    if (containerIncludes(plot_var_list, "near_surf_source")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor,
            sfc_layer_model ? sfc_layer_model->get_near_surf_source(lev) : nullptr,
            0, 0);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "sensible_heat_flux")) {
        plotfile_slab::copy_sensible_flux_or_missing(
            mf_plot_target, plot_comp_cursor, sensible_flux_source, klo, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "latent_heat_flux")) {
        plotfile_slab::copy_latent_flux_or_missing(
            mf_plot_target, plot_comp_cursor, moisture_flux_source, klo, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "shoc_u_star")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, pbl_ustar_source, klo, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "shoc_Olen")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, pbl_mo_len_source, klo, -999);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "shoc_wthv_sfc")) {
        plotfile_slab::copy_component_or_value(
            mf_plot_target, plot_comp_cursor, pbl_wthv_source, klo, -999);
        plot_comp_cursor++;
    }

    MultiFab hydrostatic_pressure(background_state[lev], make_alias, ReferenceProfile::pbase_comp, 1);
    const MultiFab* hydrostatic_pressure_ptr = (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) ? &hydrostatic_pressure : nullptr;

    const int inversion_height_comp = containerIncludes(plot_var_list, "z_inv_thetal")
        ? plot_comp_cursor++ : -1;
    const int pbl_height_tke_comp = containerIncludes(plot_var_list, "pbl_tke_top")
        ? plot_comp_cursor++ : -1;
    const int cloud_ceiling_comp = containerIncludes(plot_var_list, "cloud_top_height")
        ? plot_comp_cursor++ : -1;
    const int cloud_floor_comp = containerIncludes(plot_var_list, "cloud_base_height")
        ? plot_comp_cursor++ : -1;
    const bool wants_cloudy_pbl = (inversion_height_comp >= 0 || pbl_height_tke_comp >= 0 ||
                                 cloud_ceiling_comp >= 0 || cloud_floor_comp >= 0);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!wants_cloudy_pbl || covers_full_z,
        "2D plotfile: the condensate_present-PBL height diagnostics need every grid at level " + std::to_string(lev) +
        " to run from the bottom to the top of the domain.  Choose grids that are not decomposed "
        "in z (amr.max_grid_size_z) and refined regions that span the domain in z.");
    if (wants_cloudy_pbl) {
        if (!pbl_cloud_settings_logged) {
            plotfile_slab::report_cloudy_pbl_params(pbl_cloud_settings);
            pbl_cloud_settings_logged = true;
        }
        plotfile_slab::compute_cloudy_pbl(mf_plot_target,
            inversion_height_comp, pbl_height_tke_comp, cloud_ceiling_comp, cloud_floor_comp,
            vars_next[lev][Vars::cons], *z_phys_nd[lev], *z_surface_node[lev],
            solveConfig.humid_indices, pbl_cloud_settings,
            klo, khi, hydrostatic_pressure_ptr);
    }

    int screen_temp_comp = -1;
    int screen_vapor_mix_comp = -1;
    int low_level_source_comp = -1;
    for (const auto& name : plot_var_list) {
        const auto* descriptor = plotfile_slab::lookup_diagnostic(name);
        if (!descriptor) {
            descriptor = plotfile_slab::lookup_dynamic_soil_diagnostic(name);
        }
        if (is_low_level_diagnostic(descriptor)) {
            if (descriptor->id == plotfile_slab::DiagnosticKey::ScreenAirTemp) {
                screen_temp_comp = plot_comp_cursor;
            } else if (descriptor->id == plotfile_slab::DiagnosticKey::ScreenVaporMixRatio) {
                screen_vapor_mix_comp = plot_comp_cursor;
            } else {
                low_level_source_comp = plot_comp_cursor;
            }
            ++plot_comp_cursor;
            continue;
        }
        if (!is_land_diagnostic(descriptor)) {
            continue;
        }

        plotfile_slab::copy_land_surface_or_missing(
            mf_plot_target, plot_comp_cursor, lsm.Get_Field_Ptr(lev, name), 0, -999);
        ++plot_comp_cursor;
    }

    if (screen_temp_comp >= 0 || screen_vapor_mix_comp >= 0 ||
        low_level_source_comp >= 0) {
        screen_level_diagnostics::Sources low_level_sources;
        low_level_sources.lsm_temp_2m_vegetated =
            lsm.Get_Field_Ptr(lev, "lsmmp_temperature_2m_vegetated");
        low_level_sources.lsm_temp_2m_bare =
            lsm.Get_Field_Ptr(lev, "lsmmp_temperature_2m_bare");
        low_level_sources.lsm_vapor_ratio_vegetated =
            lsm.Get_Field_Ptr(lev, "lsmmp_water_vapor_mixing_ratio_2m_vegetated");
        low_level_sources.lsm_vapor_ratio_bare =
            lsm.Get_Field_Ptr(lev, "lsmmp_water_vapor_mixing_ratio_2m_bare");
        low_level_sources.lsm_canopy_cover =
            lsm.Get_Field_Ptr(lev, "lsmmp_vegetation_fraction");
        low_level_sources.theta_ground =
            sfc_layer_model ? sfc_layer_model->get_surf_theta(lev) : nullptr;
        low_level_sources.theta_scale =
            sfc_layer_model ? sfc_layer_model->get_t_scale(lev) : nullptr;
        low_level_sources.vapor_ratio_ground =
            sfc_layer_model ? sfc_layer_model->get_surf_q(lev) : nullptr;
        low_level_sources.vapor_ratio_scale =
            sfc_layer_model ? sfc_layer_model->get_q_scale(lev) : nullptr;
        low_level_sources.sfc_z0_height =
            sfc_layer_model ? sfc_layer_model->get_rough(lev) : nullptr;
        low_level_sources.stability_length =
            sfc_layer_model ? sfc_layer_model->get_mo_len(lev) : nullptr;
        low_level_sources.stab_fns =
            sfc_layer_model ? sfc_layer_model->stability_functions() : stability_funcs{};
        low_level_sources.origin_mask =
            sfc_layer_model ? sfc_layer_model->get_near_surf_source(lev) : nullptr;
        low_level_sources.land_flag_map =
            (land_flag_lev[lev].empty()) ? nullptr : land_flag_lev[lev][0].get();
        low_level_sources.cons = as_ground_plane(&vars_next[lev][Vars::cons]);
        low_level_sources.z_phys_nd = as_ground_plane(z_phys_nd[lev].get());
        low_level_sources.z_surface_node = z_surface_node[lev].get();
        low_level_sources.dz = geom[lev].CellSize(2);
        low_level_sources.klo = klo;
        low_level_sources.moisture_flag = solveConfig.moist_physics_kind != MoistureScheme::None;
        low_level_sources.has_land_surface =
            low_level_sources.lsm_temp_2m_vegetated != nullptr &&
            low_level_sources.lsm_temp_2m_bare != nullptr &&
            low_level_sources.lsm_vapor_ratio_vegetated != nullptr &&
            low_level_sources.lsm_vapor_ratio_bare != nullptr &&
            low_level_sources.lsm_canopy_cover != nullptr;
        screen_level_diagnostics::fill(mf_plot_target, screen_temp_comp,
                                       screen_vapor_mix_comp,
                                       low_level_source_comp,
                                       low_level_sources);
    }

    const int fixed_output_count = static_cast<int>(plot_var_list.size());
    const bool latlon_avail = (lev < static_cast<int>(north_mf.size())) &&
                             north_mf[lev] != nullptr && lon_fields[lev] != nullptr;
    const bool has_sampled_outputs = fixed_output_count < static_cast<int>(plot_field_specs.size());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!has_sampled_outputs || latlon_avail || north_mf.empty() || north_mf[0] == nullptr,
        "2D plotfile: level 0 has geo_latitude/geo_longitude arrays but this level does not, so its "
        "sampled east_wind, north_wind and wind_bearing_mf could not be rotated to is_geographic-relative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!has_sampled_outputs || starts_at_lowest_level,
        "2D plotfile: sampled-level fields need every grid at level " + std::to_string(lev) +
        " to start at the bottom of the domain. Choose grids that are not decomposed "
        "in z (amr.max_grid_size_z) and refined regions that start at the bottom.");
    MultiFab grid_angle_cos, rot_sin_mf;
    if (latlon_avail && has_sampled_outputs) {
        grid_angle_cos.define(ba2d[lev], dmap[lev], 1, 0);
        rot_sin_mf.define(ba2d[lev], dmap[lev], 1, 0);
        fill_grid_angles(grid_angle_cos, rot_sin_mf, *north_mf[lev], *lon_fields[lev], geom[lev]);
    }
    plotfile_slab::ImmersedSourceSet immersed_inputs;
    immersed_inputs.terrain_immersed_mask = blank_mf_list[lev].get();
    bool want_ibebal_faces = false;
    bool want_ibebal_heat = false;
    for (int sampled_out_index = fixed_output_count; sampled_out_index < static_cast<int>(plot_field_specs.size()); ++sampled_out_index) {
        const auto& sampled = plot_field_specs[sampled_out_index].probed_level_meta;
        if (!sampled) { continue; }
        want_ibebal_faces |= sampled->input_field == "ibebal_nfaces" ||
                            sampled->input_field == "ibebal_tskin";
        want_ibebal_heat |= sampled->input_field == "ibebal_H";
    }
    MultiFab sampled_facet_count, sampled_skin_temp, sampled_heat_flux;
    const bool have_ibebal = ibebal_params.enable &&
        lev < static_cast<int>(m_ibebal.size()) && m_ibebal[lev] != nullptr;
    if (have_ibebal && want_ibebal_faces) {
        sampled_facet_count.define(grids[lev], dmap[lev], 1, 0);
        sampled_skin_temp.define(grids[lev], dmap[lev], 1, 0);
        m_ibebal[lev]->spread_diagnostics(sampled_facet_count, sampled_skin_temp);
        immersed_inputs.ibebal_nfaces = &sampled_facet_count;
        immersed_inputs.ibebal_tskin = &sampled_skin_temp;
    }
    if (have_ibebal && want_ibebal_heat) {
        sampled_heat_flux.define(grids[lev], dmap[lev], 1, 0);
        m_ibebal[lev]->spread_field(m_ibebal[lev]->d_H, sampled_heat_flux);
        immersed_inputs.ibebal_H = &sampled_heat_flux;
    }
    for (int sampled_out_index = fixed_output_count; sampled_out_index < static_cast<int>(plot_field_specs.size()); ++sampled_out_index) {
        const auto& descriptor = plot_field_specs[sampled_out_index];
        plotfile_slab::WindSourceSet sampled_wind_sources;
        sampled_wind_sources.xvel = &vars_next[lev][Vars::xvel];
        sampled_wind_sources.yvel = &vars_next[lev][Vars::yvel];
        sampled_wind_sources.zvel = &vars_next[lev][Vars::zvel];
        if (latlon_avail) {
            sampled_wind_sources.grid_angle_cos = &grid_angle_cos;
            sampled_wind_sources.rot_sin_mf = &rot_sin_mf;
        }
        plotfile_slab::interpolate_level_component(
            mf_plot_target, plot_comp_cursor, descriptor,
            vars_next[lev][Vars::cons],
            z_phys_center[lev].get(),
            *z_phys_nd[lev],
            *z_surface_node[lev],
            z_phys_center[lev] != nullptr,
            solveConfig.humid_indices,
            klo, khi,
            sampled_wind_sources,
            hydrostatic_pressure_ptr,
            immersed_inputs);
        plot_comp_cursor++;
    }

    if (!covers_full_z) {
        SurfaceProjector planar;
        planar.define(grids[lev], ba2d[lev], dmap[lev], klo);

        for (MFIter mfi(mf_plot_target); mfi.isValid(); ++mfi) {
            if (!planar.has_surface_source(mfi.index())) {
                for (int n = 0; n < mf_plot_target.nComp(); ++n) {
                    if (n != pbl_height_comp) {
                        mf_plot_target[mfi].setVal<RunOn::Device>(-999, mf_plot_target[mfi].box(), n, 1);
                    }
                }
            }
        }
        planar.fill(mf_plot_target, geom[lev].periodicity());
    }

    if (plot_comp_cursor != dst_comp_count) {
        Abort(plotfile_slab::describe_planar_count_error(lev, plot_comp_cursor, dst_comp_count));
    }
}

void
ATMSIM::Save2DPlotFile (int which, OutputFormat plotfile_type, Vector<std::string> plot_var_list)
{
    write_station_buffers();

    const int plot_index_step = istep[0];
    const std::string plotfilename = make_planar_plotfile_name(which, plot_index_step,
                                                           snap2d_prefix_1, snap2d_prefix_2,
                                                           file_name_digits);

    const auto plot_field_specs =
        plotfile_slab::build_probed_level_descriptors(input_namespace, which,
                                                           plot_var_list, solveConfig);

    Vector<std::string> varnames;
    varnames.reserve(plot_field_specs.size());
    for (const auto& descriptor : plot_field_specs) {
        varnames.push_back(descriptor.name);
    }
    const int dst_comp_count = static_cast<int>(varnames.size());

    if (dst_comp_count == 0) return;

    Vector<MultiFab> mf(finest_level+1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        mf[lev].define(ba2d[lev], dmap[lev], dst_comp_count, 0);
    }


    for (int lev = 0; lev <= finest_level; ++lev) {
        PopulatePlot2DVars(lev, plot_var_list, varnames, plot_field_specs, mf[lev], dst_comp_count);
    }

    Vector<Geometry> level_geometries = make_planar_geometries(geom, finest_level);

    if (plotfile_type == OutputFormat::Amrex)
    {
        Print() << "Writing 2D native plotfile " << plotfilename << "\n";
        WriteMultiLevelPlotfile(plotfilename, finest_level+1,
                                GetVecOfConstPtrs(mf),
                                varnames, level_geometries, static_cast<Real>(t_new[0]), istep, refRatio());
        plotfile_slab::save_snapshot_sidecar(plotfilename, plot_field_specs);
        emitJobInfo(plotfilename, atmsim_provenance::ArtifactKind::PlanarPlotfile,
                     istep[0], t_new[0]);

    } else {
        Print() << "Writing no 2D plotfile since plotfile_type is none" << std::endl;
    }
}
