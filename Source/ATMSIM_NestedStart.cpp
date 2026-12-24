#include <algorithm>
#include <limits>
#include <filesystem>
#include <memory>
#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_SaturationUtils.H"
#include "ATMSIM.H"
#include "ATMSIM_RestartFieldLoader.H"
#include "AMReX_buildInfo.H"
#include "AMReX_FileSystem.H"
#include "AMReX_Random.H"
#include "AMReX_WriteEBSurface.H"
#include "AtmSim_EpochTime.H"
#include "AtmSim_IntervalMeansCheckpoint.H"
#include "AtmSim_OutputSelect.H"
#include "ATMSIM_Utils.H"
#include "AtmSim_PlanarBoundary.H"
#include "ATMSIM_EBALLandAverageDown.H"
#include "ATMSIM_EBALLandFill.H"
#include "ATMSIM_EBALSkinInit.H"
#include "ATMSIM_EBALSoilInit.H"
#include "ATMSIM_EBALSurfaceMaps.H"
#include "ATMSIM_EBALTypeMaps.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_TerrainFileChecks.H"
#include "ATMSIM_SourceTermHeaders.H"

using namespace amrex;

bool
ATMSIM::has_dedicated_init_file (int lev) const
{
    if (lev < 0 || lev >= static_cast<int>(init_data_paths.size())) { return false; }
    return !init_data_paths[lev].empty();
}

int
ATMSIM::init_data_count (int lev) const
{
    if (lev < 0 || lev >= static_cast<int>(init_data_paths.size())) { return 0; }
    const int n_init_files = static_cast<int>(init_data_paths[lev].size());
    return (solveConfig.startup_mode == InitialSource::PreprocFiles) ? amrex::min(1, n_init_files) : n_init_files;
}

void
ATMSIM::init_nest_start_list ()
{
    init_data_start_times.assign(max_level+1, Vector<double>{});
    nc_init_file_tagged_flags.assign(max_level+1, Vector<int>{});

}

bool
ATMSIM::nest_has_begun (int lev, int i, double t) const
{
    const double dt0 = dt[0];
    const double tol = (dt0 > 0.0 && dt0 < static_cast<double>(sentinel_large_value)) ? 1.e-3*dt0 : 0.0;
    return init_data_start_times[lev][i] <= t + tol;
}

bool
ATMSIM::nest_start_pending (int lev, double t) const
{
    if (lev < 1 || lev >= static_cast<int>(init_data_start_times.size())) { return false; }
    for (int i = 0; i < static_cast<int>(init_data_start_times[lev].size()); ++i) {
        if (!nc_init_file_tagged_flags[lev][i] && nest_has_begun(lev, i, t)) { return true; }
    }
    return false;
}

void
ATMSIM::flag_started_nest_regions ()
{
    for (int lev = 1; lev <= amrex::min(finest_level, static_cast<int>(init_data_start_times.size()) - 1); ++lev) {
        for (int i = 0; i < static_cast<int>(init_data_start_times[lev].size()); ++i) {
            if (init_data_start_times[lev][i] <= 0.0) { nc_init_file_tagged_flags[lev][i] = 1; }
        }
    }
}

bool
ATMSIM::any_nest_launch_pending (double t) const
{
    for (int lev = 1; lev <= amrex::min(finest_level+1, max_level); ++lev) {
        if (nest_start_pending(lev, t)) { return true; }
    }
    return false;
}

std::string
ATMSIM::pending_nest_path (int lo_bound_idx, int hi_bound_idx) const
{
    const int lo = amrex::max(lo_bound_idx, 1);
    const int hi = amrex::min(hi_bound_idx, static_cast<int>(init_data_start_times.size()) - 1);
    for (int lev = lo; lev <= hi; ++lev) {
        for (int i = 0; i < static_cast<int>(init_data_start_times[lev].size()); ++i) {
            if (init_data_start_times[lev][i] > 0.0) {
                return "sim.nc_init_file_" + std::to_string(lev) + " entry " + std::to_string(i)
                       + " (" + init_data_paths[lev][i] + "), which starts at t = "
                       + std::to_string(init_data_start_times[lev][i]) + " s";
            }
        }
    }
    return {};
}

bool
ATMSIM::has_own_lower_input (int lev) const
{
    if (lev < 1 || lev >= static_cast<int>(lower_bdy_paths_by_level.size())) { return false; }
    return !lower_bdy_paths_by_level[lev].empty();
}

void
ATMSIM::resample_mapfac_from_coarse (int lev)
{
    static_assert(MapFactorField::m_y == MapFactorField::m_x,
                  "resample_mapfac_from_coarse nests the cell areas only for isotropic map factors");

    AMREX_ALWAYS_ASSERT(lev > 0);
    AMREX_ALWAYS_ASSERT(mapfac[lev].size() == mapfac[lev-1].size());

    for (int i = 0; i < mapfac[lev].size(); i++)
    {
        if (!mapfac[lev][i] || !mapfac[lev-1][i]) { continue; }

        const IndexType ixtype = mapfac[lev][i]->boxArray().ixType();
        Interpolater* mapper = &cell_cons_interp;
        int bccomp           = BoundaryFieldIds::state_bc;
        if (ixtype.nodeCentered(0)) {
            mapper = &face_cons_linear_interp;
            bccomp = BoundaryFieldIds::x_vel_bc;
        } else if (ixtype.nodeCentered(1)) {
            mapper = &face_cons_linear_interp;
            bccomp = BoundaryFieldIds::y_vel_bc;
        }

        IntVect ngv = mapfac[lev][i]->nGrowVect(); ngv[2] = 0;

        const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);

        const bool mapfac_areal = !ixtype.nodeCentered(0) && !ixtype.nodeCentered(1);

        const MultiFab& mf_c = *mapfac[lev-1][i];
        MultiFab q_c(mf_c.boxArray(), mf_c.DistributionMap(), 1, mf_c.nGrowVect());
        for (MFIter mfi(q_c); mfi.isValid(); ++mfi) {
            const auto& q = q_c.array(mfi);
            const auto& m = mf_c.const_array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept
            {
                q(ii,jj,kk) = (mapfac_areal) ? one / (m(ii,jj,kk) * m(ii,jj,kk)) : one / m(ii,jj,kk);
            });
        }

        MultiFab& mf_f = *mapfac[lev][i];
        MultiFab q_f(mf_f.boxArray(), mf_f.DistributionMap(), 1, mf_f.nGrowVect());
        q_f.setVal(one);

        InterpFromCoarseLevel(q_f, ngv, ngv,
                              q_c, 0, 0, 1,
                              geom[lev-1], geom[lev],
                              ratio_2d, mapper,
                              domain_bc_records, bccomp);

        for (MFIter mfi(mf_f); mfi.isValid(); ++mfi) {
            const auto& m = mf_f.array(mfi);
            const auto& q = q_f.const_array(mfi);
            ParallelFor(amrex::grow(mfi.validbox(), ngv), [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept
            {
                m(ii,jj,kk) = (mapfac_areal) ? one / std::sqrt(q(ii,jj,kk)) : one / q(ii,jj,kk);
            });
        }

        mapfac[lev][i]->FillBoundary(geom[lev].periodicity());
    }
}

void
ATMSIM::resample_psfc_from_coarse (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0);

    if (solveConfig.startup_mode != InitialSource::MESOInput) { return; }

    if (!mf_surface_pressure[lev] || !mf_surface_pressure[lev-1]) { return; }

    IntVect ngv = mf_surface_pressure[lev]->nGrowVect(); ngv[2] = 0;

    const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);

    ebal_extend_halo(*mf_surface_pressure[lev-1], geom[lev-1]);
    InterpFromCoarseLevel(*mf_surface_pressure[lev], ngv, IntVect(0,0,0),
                          *mf_surface_pressure[lev-1], 0, 0, 1,
                          geom[lev-1], geom[lev],
                          ratio_2d, &cell_cons_interp,
                          domain_bc_records, BoundaryFieldIds::state_bc);

    mf_surface_pressure[lev]->FillBoundary(geom[lev].periodicity());
}

void
ATMSIM::resample_land_masks_from_coarse (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0);

    if (solveConfig.startup_mode != InitialSource::MESOInput) { return; }

    auto entry = [] (Vector<Vector<std::unique_ptr<iMultiFab>>>& v, int l) -> iMultiFab*
                 { return (v[l].empty()) ? nullptr : v[l][0].get(); };

    Vector<iMultiFab*> fine = {entry(    land_flag_lev,lev),
                               base_lmask_lev[lev].get(),
                               entry(vegetation_class_lev,lev),
                               entry(soil_class_lev,lev)};

    Vector<iMultiFab*> crse = {entry(    land_flag_lev,lev-1),
                               base_lmask_lev[lev-1].get(),
                               entry(vegetation_class_lev,lev-1),
                               entry(soil_class_lev,lev-1)};

    const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);

    for (int n = 0; n < fine.size(); n++)
    {
        if (!fine[n] || !crse[n]) { continue; }

        const bool is_surf_mask_comp = (n == 0);

        IntVect ngc = crse[n]->nGrowVect(); ngc[2] = 0;
        IntVect ngf = fine[n]->nGrowVect(); ngf[2] = 0;

        MultiFab coarse_scalar_staging(crse[n]->boxArray(), crse[n]->DistributionMap(), 1, ngc);
        MultiFab fine_scratch(fine[n]->boxArray(), fine[n]->DistributionMap(), 1, ngf);

        for (MFIter mfi(coarse_scalar_staging, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& gbx = mfi.growntilebox(ngc);
            const Array4<      Real>& target_arr = coarse_scalar_staging.array(mfi);
            const Array4<const int >& src_cell_view = crse[n]->const_array(mfi);
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                target_arr(i,j,k) = static_cast<Real>(src_cell_view(i,j,k));
            });
        }

        InterpFromCoarseLevel(fine_scratch, ngf, ngf,
                              coarse_scalar_staging, 0, 0, 1,
                              geom[lev-1], geom[lev],
                              ratio_2d, &pc_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);

        for (MFIter mfi(fine_scratch, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& gbx = mfi.growntilebox(ngf);
            const Array4<       int>& target_arr = fine[n]->array(mfi);
            const Array4<const Real>& src_cell_view = fine_scratch.const_array(mfi);
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int injected = static_cast<int>(std::round(src_cell_view(i,j,k)));
                target_arr(i,j,k) = (is_surf_mask_comp && target_arr(i,j,k) == 2) ? 2 : injected;
            });
        }

        fine[n]->FillBoundary(geom[lev].periodicity());
    }
}

void
ATMSIM::ResampleSurfaceArrays (int lev, const BoxArray& plane_grids_2d, const DistributionMapping& plane_distribution_2d)
{
    if (lev == 0) { return; }

    const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);

    if (!has_dedicated_init_file(lev)) {
        resample_mapfac_from_coarse(lev);
        resample_psfc_from_coarse(lev);
        resample_land_masks_from_coarse(lev);
    }

    if (solveConfig.land_model_type == LandModelScheme::SLM &&
        surface_precip_mf[lev-1] && surface_precip_mf[lev]) {
        IntVect ngv = surface_precip_mf[lev]->nGrowVect(); ngv[2] = 0;
        InterpFromCoarseLevel(*surface_precip_mf[lev], ngv, IntVect(0,0,0),
                              *surface_precip_mf[lev-1], 0, 0, 1,
                              geom[lev-1], geom[lev],
                              ratio_2d, &cell_cons_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);
    }

    if (lon_fields[lev-1] && !lon_fields[lev]) {
        auto ngv = lon_fields[lev-1]->nGrowVect(); ngv[2] = 0;
        lon_fields[lev] = std::make_unique<MultiFab>(plane_grids_2d,plane_distribution_2d,1,ngv);
        InterpFromCoarseLevel(*lon_fields[lev], ngv, IntVect(0,0,0),
                              *lon_fields[lev-1], 0, 0, 1,
                              geom[lev-1], geom[lev],
                              ratio_2d, &cell_cons_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);
    }
    if (north_mf[lev-1] && !north_mf[lev]) {
        auto ngv = north_mf[lev-1]->nGrowVect(); ngv[2] = 0;
        north_mf[lev] = std::make_unique<MultiFab>(plane_grids_2d,plane_distribution_2d,1,ngv);
        InterpFromCoarseLevel(*north_mf[lev], ngv, IntVect(0,0,0),
                              *north_mf[lev-1], 0, 0, 1,
                              geom[lev-1], geom[lev],
                              ratio_2d, &cell_cons_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);
    }
    if (sinLatMap_m[lev-1] && !sinLatMap_m[lev]) {
        auto ngv = sinLatMap_m[lev-1]->nGrowVect(); ngv[2] = 0;
        sinLatMap_m[lev] = std::make_unique<MultiFab>(plane_grids_2d,plane_distribution_2d,1,ngv);
        InterpFromCoarseLevel(*sinLatMap_m[lev], ngv, ngv,
                              *sinLatMap_m[lev-1], 0, 0, 1,
                              geom[lev-1], geom[lev],
                              ratio_2d, &cell_cons_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);
    }
    if (latCosine_m[lev-1] && !latCosine_m[lev]) {
        auto ngv = latCosine_m[lev-1]->nGrowVect(); ngv[2] = 0;
        latCosine_m[lev] = std::make_unique<MultiFab>(plane_grids_2d,plane_distribution_2d,1,ngv);
        InterpFromCoarseLevel(*latCosine_m[lev], ngv, ngv,
                              *latCosine_m[lev-1], 0, 0, 1,
                              geom[lev-1], geom[lev],
                              ratio_2d, &cell_cons_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);
    }
    for (auto* level_field_table : {&sst_by_lev, &tsk_by_lev}) {
        if (!(*level_field_table)[lev-1][0] && !(*level_field_table)[lev][0]) { continue; }
        int n_time_skip       = 0;
        int n_interp_times = 1;
        for (int n = n_time_skip; n < n_interp_times; n++) {
            ResampleSurfaceTimeSlice(lev, n, *level_field_table, plane_grids_2d, plane_distribution_2d);
        }
    }

    if (has_dedicated_init_file(lev)) { return; }

    Real fill_time = 0.0;
    Vector<Real> ftime    = {static_cast<Real>(fill_time), static_cast<Real>(fill_time)};
    Vector<Real> ctime    = {static_cast<Real>(fill_time), static_cast<Real>(fill_time)};
    if (north_mf[lev]) {
        Vector<MultiFab*> fmf = {north_mf[lev  ].get(), north_mf[lev  ].get()};
        Vector<MultiFab*> cmf = {north_mf[lev-1].get(), north_mf[lev-1].get()};
        IntVect ngv = north_mf[lev]->nGrowVect(); ngv[2] = 0;
        Interpolater* mapper = &cell_cons_interp;
        FillPatchTwoLevels(*north_mf[lev].get(), ngv, IntVect(0,0,0),
                           fill_time, cmf, ctime, fmf, ftime,
                           0, 0, 1, geom[lev-1], geom[lev],
                           ratio_2d, mapper, domain_bc_records,
                           BoundaryFieldIds::state_bc);
    }
    if (lon_fields[lev]) {
        Vector<MultiFab*> fmf = {lon_fields[lev  ].get(), lon_fields[lev  ].get()};
        Vector<MultiFab*> cmf = {lon_fields[lev-1].get(), lon_fields[lev-1].get()};
        IntVect ngv = lon_fields[lev]->nGrowVect(); ngv[2] = 0;
        Interpolater* mapper = &cell_cons_interp;
        FillPatchTwoLevels(*lon_fields[lev].get(), ngv, IntVect(0,0,0),
                           fill_time, cmf, ctime, fmf, ftime,
                           0, 0, 1, geom[lev-1], geom[lev],
                           ratio_2d, mapper, domain_bc_records,
                           BoundaryFieldIds::state_bc);
    }
    if (sinLatMap_m[lev]) {
        Vector<MultiFab*> fmf = {sinLatMap_m[lev  ].get(), sinLatMap_m[lev  ].get()};
        Vector<MultiFab*> cmf = {sinLatMap_m[lev-1].get(), sinLatMap_m[lev-1].get()};
        IntVect ngv = sinLatMap_m[lev]->nGrowVect(); ngv[2] = 0;
        Interpolater* mapper = &cell_cons_interp;
        FillPatchTwoLevels(*sinLatMap_m[lev].get(), ngv, IntVect(0,0,0),
                           fill_time, cmf, ctime, fmf, ftime,
                           0, 0, 1, geom[lev-1], geom[lev],
                           ratio_2d, mapper, domain_bc_records,
                           BoundaryFieldIds::state_bc);
    }
    if (latCosine_m[lev]) {
        Vector<MultiFab*> fmf = {latCosine_m[lev  ].get(), latCosine_m[lev  ].get()};
        Vector<MultiFab*> cmf = {latCosine_m[lev-1].get(), latCosine_m[lev-1].get()};
        IntVect ngv = latCosine_m[lev]->nGrowVect(); ngv[2] = 0;
        Interpolater* mapper = &cell_cons_interp;
        FillPatchTwoLevels(*latCosine_m[lev].get(), ngv, IntVect(0,0,0),
                           fill_time, cmf, ctime, fmf, ftime,
                           0, 0, 1, geom[lev-1], geom[lev],
                           ratio_2d, mapper, domain_bc_records,
                           BoundaryFieldIds::state_bc);
    }
}

void
ATMSIM::ResampleSurfaceTimeSlice (int lev, int n, Vector<Vector<std::unique_ptr<MultiFab>>>& level_field_table,
                        const BoxArray& plane_grids_2d, const DistributionMapping& plane_distribution_2d)
{
    AMREX_ALWAYS_ASSERT(lev > 0);

    auto& crse = level_field_table[lev-1];
    auto& fine = level_field_table[lev];

    const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);

    if (crse[0]) {
        if (fine.size() < crse.size()) {
            fine.resize(crse.size());
        }
        if (n < static_cast<int>(crse.size()) && crse[n] && !fine[n]) {
            auto ngv = crse[0]->nGrowVect(); ngv[2] = 0;
            fine[n] = std::make_unique<MultiFab>(plane_grids_2d,plane_distribution_2d,1,ngv);
            InterpFromCoarseLevel(*fine[n], ngv, ngv,
                                  *crse[n], 0, 0, 1,
                                  geom[lev-1], geom[lev],
                                  ratio_2d, &cell_cons_interp,
                                  domain_bc_records, BoundaryFieldIds::state_bc);
        }
    }

    if (has_dedicated_init_file(lev)) { return; }

    if (fine[0] && n < static_cast<int>(fine.size()) && n < static_cast<int>(crse.size()) &&
        fine[n] && crse[n])
    {
        Real fill_time = 0.0;
        Vector<Real> ftime    = {static_cast<Real>(fill_time), static_cast<Real>(fill_time)};
        Vector<Real> ctime    = {static_cast<Real>(fill_time), static_cast<Real>(fill_time)};
        Vector<MultiFab*> fmf = {fine[n].get(), fine[n].get()};
        Vector<MultiFab*> cmf = {crse[n].get(), crse[n].get()};
        IntVect ngv = fine[n]->nGrowVect(); ngv[2] = 0;
        Interpolater* mapper = &cell_cons_interp;
        FillPatchTwoLevels(*fine[n].get(), ngv, IntVect(0,0,0),
                           fill_time, cmf, ctime, fmf, ftime,
                           0, 0, 1, geom[lev-1], geom[lev],
                           ratio_2d, mapper, domain_bc_records,
                           BoundaryFieldIds::state_bc);
    }
}
