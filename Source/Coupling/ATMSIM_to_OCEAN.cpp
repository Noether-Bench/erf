#include <ATMSIM.H>
#include <AtmSim_EarthRelativeWind.H>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_LatLonMap.H>
#include <ATMSIM_SaturationUtils.H>
#include <WriteStepOutputs/ATMSIM_SurfaceFluxReport.H>
#include <ATMSIM_SurfaceRainfall.H>

#include <AMReX_Box.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <limits>

namespace atmsim_detail_to_OCEAN {
constexpr int iZonalWind = 0, iMeridWind = 1, iSurfPressure = 2, iRH = 3, iAirTemp = 4;
constexpr int iCloudFlag = 5, iPrecipRate  = 6, iShortwave = 7, iLongwave = 8;
constexpr int nStateSlots = 9;

constexpr int iStressX = 0, iStressY = 1, iSensibleFlux = 2, iLatentFlux = 3;
constexpr int iFluxShortwave = 4, iFluxLongwave = 5, iFluxPrecip = 6, iFluxEvaporation = 7;
constexpr int nFluxSlots = 8;

void
PrintSlotSummary (const char* label, const amrex::MultiFab& mf, int comp = 0)
{
    amrex::Print() << "ATMSIM flux-pack " << label
                   << ": min=" << mf.min(comp)
                   << " max=" << mf.max(comp) << "\n";
}

void
FillEarthComponents (amrex::MultiFab& en, const amrex::MultiFab& fx, const amrex::MultiFab& fy,
               int k, const amrex::MultiFab* grid_angle_cos, const amrex::MultiFab* rot_sin_mf)
{
    using namespace amrex;
    const bool rotate = grid_angle_cos != nullptr && rot_sin_mf != nullptr;
    if (rotate) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            grid_angle_cos->boxArray() == en.boxArray() &&
            grid_angle_cos->DistributionMap() == en.DistributionMap(),
            "The coupler's grid orientation is not on the level-0 2D layout");
    }
    for (MFIter mfi(en, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& b3 = fx.box(mfi.index());
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(b3.smallEnd(2) <= k && b3.bigEnd(2) >= k,
            "FillEarthComponents needs each level-0 box to span the surface plane.");
        const Box bx = mfi.tilebox();
        auto const& ux = fx.const_array(mfi);
        auto const& vy = fy.const_array(mfi);
        auto const& e  = en.array(mfi);
        if (rotate) {
            auto const& ca = grid_angle_cos->const_array(mfi);
            auto const& sa = rot_sin_mf->const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int n) {
                const Real u = Real(0.5) * (ux(i,j,k) + ux(i+1,j,k));
                const Real v = Real(0.5) * (vy(i,j,k) + vy(i,j+1,k));
                atmsim_earth_wind::rotate_to_earth(u, v, ca(i,j,n), sa(i,j,n), e(i,j,n,0), e(i,j,n,1));
            });
        } else {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int n) {
                e(i,j,n,0) = Real(0.5) * (ux(i,j,k) + ux(i+1,j,k));
                e(i,j,n,1) = Real(0.5) * (vy(i,j,k) + vy(i,j+1,k));
            });
        }
    }
}

void
RotateToEarthFrame (amrex::MultiFab& v, const amrex::MultiFab* grid_angle_cos,
                   const amrex::MultiFab* rot_sin_mf)
{
    using namespace amrex;
    if (grid_angle_cos == nullptr || rot_sin_mf == nullptr) { return; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid_angle_cos->boxArray() == v.boxArray() &&
        grid_angle_cos->DistributionMap() == v.DistributionMap(),
        "The coupler's grid orientation is not on the level-0 2D layout");
    for (MFIter mfi(v, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        auto const& e  = v.array(mfi);
        auto const& ca = grid_angle_cos->const_array(mfi);
        auto const& sa = rot_sin_mf->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int n) {
            const Real u = e(i,j,n,0);
            const Real w = e(i,j,n,1);
            atmsim_earth_wind::rotate_to_earth(u, w, ca(i,j,n), sa(i,j,n), e(i,j,n,0), e(i,j,n,1));
        });
    }
}


amrex::BoxArray
StencilSourceBoxes (const amrex::MultiFab& src,
                      const amrex::MultiFab& dst,
                      const amrex::iMultiFab& source_index_map,
                      int max_stencil_size)
{
    using namespace amrex;

    const Box source_domain = src.boxArray().minimalBox();
    const int nboxes = static_cast<int>(dst.boxArray().size());
    constexpr int int_limit = std::numeric_limits<int>::max();

    Vector<int> lo(2 * nboxes,  int_limit);
    Vector<int> hi(2 * nboxes, -int_limit);

    for (MFIter mfi(dst); mfi.isValid(); ++mfi) {
        const int b = mfi.index();
        const Box bx = mfi.validbox();
        auto const& idx = source_index_map.const_array(mfi);

        ReduceOps<ReduceOpMin, ReduceOpMin, ReduceOpMax, ReduceOpMax> reduce_op;
        ReduceData<int, int, int, int> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            int i_min = int_limit, j_min = int_limit, i_max = -int_limit, j_max = -int_limit;
            for (int m = 0; m < max_stencil_size; ++m) {
                const int si = idx(i, j, k, m * 3);
                const int sj = idx(i, j, k, m * 3 + 1);
                if (si < 0 || sj < 0) { continue; }
                i_min = amrex::min(i_min, si); i_max = amrex::max(i_max, si);
                j_min = amrex::min(j_min, sj); j_max = amrex::max(j_max, sj);
            }
            return {i_min, j_min, i_max, j_max};
        });

        auto const& hv = reduce_data.value(reduce_op);
        lo[2*b  ] = amrex::get<0>(hv); lo[2*b+1] = amrex::get<1>(hv);
        hi[2*b  ] = amrex::get<2>(hv); hi[2*b+1] = amrex::get<3>(hv);
    }

    ParallelDescriptor::ReduceIntMin(lo.dataPtr(), static_cast<int>(lo.size()));
    ParallelDescriptor::ReduceIntMax(hi.dataPtr(), static_cast<int>(hi.size()));

    const IndexType source_index_type = src.boxArray().ixType();

    BoxList bl(source_index_type);
    for (int b = 0; b < nboxes; ++b) {
        Box need;
        if (lo[2*b] > hi[2*b] || lo[2*b+1] > hi[2*b+1]) {
            need = Box(source_domain.smallEnd(), source_domain.smallEnd(), source_index_type);
        } else {
            need = Box(IntVect(lo[2*b], lo[2*b+1], source_domain.smallEnd(2)),
                       IntVect(hi[2*b], hi[2*b+1], source_domain.bigEnd(2)),
                       source_index_type);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                source_domain.contains(need),
                "StencilSourceBoxes: a remap stencil references a source index outside the source domain.");
            need &= source_domain;
        }
        bl.push_back(need);
    }
    return BoxArray(std::move(bl));
}

void
StencilRemapInto (const amrex::MultiFab& src,
                        amrex::MultiFab& dst,
                        const amrex::MultiFab& interp_wgt_mf,
                        const amrex::iMultiFab& source_index_map,
                        int max_stencil_size,
                        const amrex::MultiFab* destination_mask = nullptr,
                        amrex::Real default_fill_value = amrex::Real(0.0))
{
    using namespace amrex;

    MultiFab source_on_target(StencilSourceBoxes(src, dst, source_index_map, max_stencil_size),
                        dst.DistributionMap(), src.nComp(), 0);
    source_on_target.setVal(0.0);
    source_on_target.ParallelCopy(src);

    dst.setVal(0.0);

    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();

        auto const& w_comp_view   = interp_wgt_mf.const_array(mfi);
        auto const& index_arr = source_index_map.const_array(mfi);
        auto const& src_cell_view = source_on_target.const_array(mfi);
        auto        target_arr = dst.array(mfi);
        const bool is_masked = (destination_mask != nullptr);
        auto const& mask_arr = is_masked ? destination_mask->const_array(mfi) : Array4<const Real>{};

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            if (index_arr(i, j, k, 0) < 0) {
                target_arr(i, j, k) = default_fill_value;
                return;
            }

            Real sum = 0.0;
            for (int m = 0; m < max_stencil_size; ++m) {
                Real w = w_comp_view(i, j, k, m);
                if (w > 0.0) {
                    int src_i = index_arr(i, j, k, m * 3);
                    int src_j_cell = index_arr(i, j, k, m * 3 + 1);
                    int source_k = index_arr(i, j, k, m * 3 + 2);

                    sum += w * src_cell_view(src_i, src_j_cell, source_k);
                }
            }
            if (is_masked) {
                const Real mask = mask_arr(i, j, k);
                sum = mask * sum + (Real(1.0) - mask) * default_fill_value;
            }
            target_arr(i, j, k) = sum;
        });
    }
}

template <class MF>
MF&
EnsureSurfaceField (std::unique_ptr<MF>& mf, const amrex::BoxArray& ba,
                       const amrex::DistributionMapping& dm)
{
    if (mf == nullptr || mf->boxArray() != ba || mf->DistributionMap() != dm) {
        mf = std::make_unique<MF>(ba, dm, 1, 0);
    }
    return *mf;
}

template <class MF>
void
UpsampleFromCoarse (MF& fine, const MF& crse, const amrex::IntVect& ratio)
{
    using namespace amrex;
    const IntVect rr(AMREX_D_DECL(ratio[0], ratio[1], 1));
    const int ncomp = fine.nComp();
    MF coarse_on_fine(amrex::coarsen(fine.boxArray(), rr), fine.DistributionMap(), ncomp, 0);
    coarse_on_fine.ParallelCopy(crse, 0, 0, ncomp);
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        auto const& f = fine.array(mfi);
        auto const& c = coarse_on_fine.const_array(mfi);
        const int rx = rr[0];
        const int ry = rr[1];
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) {
            const int ic = (i >= 0) ? i / rx : -((-i - 1) / rx) - 1;
            const int jc = (j >= 0) ? j / ry : -((-j - 1) / ry) - 1;
            f(i,j,k,n) = c(ic,jc,k,n);
        });
    }
}
}
using namespace atmsim_detail_to_OCEAN;

ATMSIM::OceanCouplingFields&
ATMSIM::OceanCouplingFieldsAt (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0 && lev <= finest_level);
    if (static_cast<int>(m_ocean_fields_by_level.size()) <= finest_level) {
        m_ocean_fields_by_level.resize(finest_level + 1);
    }
    return m_ocean_fields_by_level[lev];
}

void
ATMSIM::PropagateCurrentsToFiner (int lev_min)
{
    lev_min = std::max(lev_min, 1);
    SurfaceBoundary* sfc_layer = m_SurfaceLayer[amrex::Orientation::zlo()].get();
    if (m_ocean_current_east == nullptr || sfc_layer == nullptr || lev_min > finest_level) { return; }
    const bool rotate = m_grid_rotation_cos != nullptr && m_grid_rotation_sin != nullptr;
    const amrex::MultiFab*  u_drift  = m_ocean_current_east.get();
    const amrex::MultiFab*  v_drift = m_ocean_current_north.get();
    const amrex::iMultiFab* valid = m_ocean_current_valid.get();
    const amrex::MultiFab*  rotation_cos = m_grid_rotation_cos.get();
    const amrex::MultiFab*  rotation_sin = m_grid_rotation_sin.get();
    if (lev_min > 1) {
        auto& c = OceanCouplingFieldsAt(lev_min - 1);
        u_drift  = c.ocean_current_east.get();
        v_drift = c.ocean_current_north.get();
        valid = c.ocean_current_mask.get();
        rotation_cos = c.grid_angle_cos.get();
        rotation_sin = c.rot_sin_mf.get();
    }
    for (int lev = lev_min; lev <= finest_level; ++lev) {
        auto& f = OceanCouplingFieldsAt(lev);
        const amrex::IntVect rr = refRatio(lev - 1);
        UpsampleFromCoarse(EnsureSurfaceField(f.ocean_current_east, ba2d[lev], dmap[lev]), *u_drift, rr);
        UpsampleFromCoarse(EnsureSurfaceField(f.ocean_current_north, ba2d[lev], dmap[lev]), *v_drift, rr);
        UpsampleFromCoarse(EnsureSurfaceField(f.ocean_current_mask, ba2d[lev], dmap[lev]), *valid, rr);
        if (rotate) {
            UpsampleFromCoarse(EnsureSurfaceField(f.grid_angle_cos, ba2d[lev], dmap[lev]), *rotation_cos, rr);
            UpsampleFromCoarse(EnsureSurfaceField(f.rot_sin_mf, ba2d[lev], dmap[lev]), *rotation_sin, rr);
            rotation_cos = f.grid_angle_cos.get();
            rotation_sin = f.rot_sin_mf.get();
        }
        sfc_layer->update_coupled_surface_drift(lev, *f.ocean_current_east, *f.ocean_current_north,
                                                      f.ocean_current_mask.get(),
                                                      rotate ? f.grid_angle_cos.get() : nullptr,
                                                      rotate ? f.rot_sin_mf.get() : nullptr);
        u_drift  = f.ocean_current_east.get();
        v_drift = f.ocean_current_north.get();
        valid = f.ocean_current_mask.get();
    }
}

void
ATMSIM::PropagateSeaSurfaceTempToFiner (int lev_min)
{
    lev_min = std::max(lev_min, 1);
    SurfaceBoundary* sfc_layer = m_SurfaceLayer[amrex::Orientation::zlo()].get();
    if (m_ocean_surface_temp == nullptr || sfc_layer == nullptr || lev_min > finest_level) { return; }
    const amrex::MultiFab*  sst   = m_ocean_surface_temp.get();
    const amrex::iMultiFab* valid = m_ocean_surface_temp_valid.get();
    if (lev_min > 1) {
        auto& c = OceanCouplingFieldsAt(lev_min - 1);
        sst   = c.sst.get();
        valid = c.sst_ok_mask.get();
    }
    for (int lev = lev_min; lev <= finest_level; ++lev) {
        auto& f = OceanCouplingFieldsAt(lev);
        const amrex::IntVect rr = refRatio(lev - 1);
        UpsampleFromCoarse(EnsureSurfaceField(f.sst, ba2d[lev], dmap[lev]), *sst, rr);
        UpsampleFromCoarse(EnsureSurfaceField(f.sst_ok_mask, ba2d[lev], dmap[lev]), *valid, rr);
        sfc_layer->update_coupled_sea_ptr(lev, f.sst.get(), f.sst_ok_mask.get());
        sst   = f.sst.get();
        valid = f.sst_ok_mask.get();
    }
}

double
ATMSIM::AdvanceSingleStep (double  , double  )
{
    double cur_time = t_new[0];
    const int step = istep[0];

    if (start_time + cur_time >= stop_time) {
        return 0.0;
    }

    if (m_air_to_sea_precip_accum == nullptr && HasOceanPrecipInput()) {
        m_air_to_sea_precip_accum = std::make_unique<amrex::MultiFab>(ba2d[0], dmap[0], 1, 0);
        m_air_to_sea_precip_rate  = std::make_unique<amrex::MultiFab>(ba2d[0], dmap[0], 1, 0);
        SampleCouplingPrecip(*m_air_to_sea_precip_accum);
        m_air_to_sea_precip_rate->setVal(amrex::Real(0.0));
        m_air_to_sea_precip_time = t_new[0];
    }

    ComputeDt(step);

    int iteration = 1;
    timeStep(0, cur_time, iteration);
    cur_time += dt[0];

    post_timestep(step, cur_time, dt[0]);

    SaveAtIntermediateTime(step, cur_time);

    return dt[0];
}

void
ATMSIM::SetAtmosOceanLink (bool driver_coupling_on,
                                          bool two_way_coupling_on,
                                          bool state_contract_on)
{
    m_driver_has_air_to_sea_coupling = driver_coupling_on;
    m_driver_bidirectional_link = two_way_coupling_on;
    m_driver_air_to_sea_state_mode = state_contract_on;
}

void
ATMSIM::SetOceanStateContract (bool state_contract_on)
{
    m_driver_air_to_sea_state_mode = state_contract_on;
}

void
ATMSIM::FetchOceanToAtmosSurfaceGrid (amrex::BoxArray& ba,
                                   amrex::DistributionMapping& dm)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !ba2d.empty() && ba2d[0].size() == grids[0].size(),
        "ATMSIM::FetchOceanToAtmosSurfaceGrid requires the level-0 2D layout after InitData.");
    ba = ba2d[0];
    dm = dmap[0];
}

void
ATMSIM::FetchOceanToAtmosCenterCoords (const amrex::MultiFab*& cc_longitude,
                                      const amrex::MultiFab*& north_cc) const
{
    if (lon_fields.empty() || north_mf.empty() ||
        lon_fields[0] == nullptr || north_mf[0] == nullptr) {
        cc_longitude = nullptr;
        north_cc = nullptr;
        return;
    }
    cc_longitude = lon_fields[0].get();
    north_cc = north_mf[0].get();
}

void
ATMSIM::FetchLandFlags (const amrex::iMultiFab*& land_flag) const
{
    if (land_flag_lev.empty() || land_flag_lev[0].empty() || land_flag_lev[0][0] == nullptr) {
        land_flag = nullptr;
        return;
    }
    land_flag = land_flag_lev[0][0].get();
}

bool
ATMSIM::HasOceanPrecipInput () const
{
    return micro != nullptr &&
           sfc_precip_has_any_source(micro->Get_SurfPrecipTallyPtrs(0));
}

void
ATMSIM::SampleCouplingPrecip (amrex::MultiFab& surf_precip_accum) const
{
    using namespace amrex;
    const SfcPrecipAccumFields src = micro->Get_SurfPrecipTallyPtrs(0);
    const bool has_total_precip   = sfc_precip_has_source(src.total);
    const bool has_liquid    = sfc_precip_has_source(src.rainfall_src);
    const bool has_crystal    = sfc_precip_has_source(src.snowfall_src);
    const bool has_soft_ice = sfc_precip_has_source(src.soft_ice);
    const bool has_hard_ice    = sfc_precip_has_source(src.hard_ice);
    const Real scale_total   = src.total.scale_to_kg_m2;
    const Real scale_liquid    = src.rainfall_src.scale_to_kg_m2;
    const Real scale_crystal    = src.snowfall_src.scale_to_kg_m2;
    const Real scale_soft_ice = src.soft_ice.scale_to_kg_m2;
    const Real scale_hard_ice    = src.hard_ice.scale_to_kg_m2;
    const int klo = geom[0].Domain().smallEnd(2);

    for (MFIter mfi(surf_precip_accum, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        auto a = surf_precip_accum.array(mfi);
        const auto total   = has_total_precip   ? src.total.accum->const_array(mfi)   : Array4<const Real>{};
        const auto rainfall_src    = has_liquid    ? src.rainfall_src.accum->const_array(mfi)    : Array4<const Real>{};
        const auto snowfall_src    = has_crystal    ? src.snowfall_src.accum->const_array(mfi)    : Array4<const Real>{};
        const auto soft_ice = has_soft_ice ? src.soft_ice.accum->const_array(mfi) : Array4<const Real>{};
        const auto hard_ice    = has_hard_ice    ? src.hard_ice.accum->const_array(mfi)    : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real v = Real(0.0);
            if (has_total_precip) {
                v = total(i,j,klo) * scale_total;
            } else {
                if (has_liquid)    { v += rainfall_src(i,j,klo)    * scale_liquid; }
                if (has_crystal)    { v += snowfall_src(i,j,klo)    * scale_crystal; }
                if (has_soft_ice) { v += soft_ice(i,j,klo) * scale_soft_ice; }
                if (has_hard_ice)    { v += hard_ice(i,j,klo)    * scale_hard_ice; }
            }
            a(i,j,k) = v;
        });
    }
}

void
ATMSIM::ListFillableOceanLanes (bool fill_contract_flag,
                                   amrex::Vector<int>& lane_fill_flags) const
{
    const int lev = 0;
    const bool vapor_on  = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const bool radiation_enabled = HasActiveRadiation();
    const bool has_subgrid_heat  = (!subfilter_hfx3_lev.empty()  && subfilter_hfx3_lev[lev]  != nullptr);
    const bool has_subgrid_moist = (!subfilter_q1fx3_lev.empty() && subfilter_q1fx3_lev[lev] != nullptr);
    const bool has_precip_input    = HasOceanPrecipInput();

    if (fill_contract_flag) {
        lane_fill_flags.resize(nStateSlots, 0);
        lane_fill_flags[iZonalWind] = 1;
        lane_fill_flags[iMeridWind] = 1;
        lane_fill_flags[iSurfPressure]  = 1;
        lane_fill_flags[iAirTemp]  = 1;
        lane_fill_flags[iRH]    = 0;
        lane_fill_flags[iPrecipRate]  = has_precip_input ? 1 : 0;
        lane_fill_flags[iCloudFlag] = (vapor_on &&
                            (solveConfig.humid_indices.qc != -1 ||
                             solveConfig.humid_indices.qi != -1)) ? 1 : 0;
        lane_fill_flags[iShortwave] = radiation_enabled ? 1 : 0;
        lane_fill_flags[iLongwave] = radiation_enabled ? 1 : 0;
    } else {
        lane_fill_flags.resize(nFluxSlots, 0);
        const bool has_stress = Tau[lev][StressIndex::stress13_mf] != nullptr &&
                             Tau[lev][StressIndex::stress23_mf] != nullptr;
        lane_fill_flags[iStressX]      = has_stress ? 1 : 0;
        lane_fill_flags[iStressY]      = has_stress ? 1 : 0;
        lane_fill_flags[iSensibleFlux]    = has_subgrid_heat  ? 1 : 0;
        lane_fill_flags[iLatentFlux]    = has_subgrid_moist ? 1 : 0;
        lane_fill_flags[iFluxShortwave] = radiation_enabled ? 1 : 0;
        lane_fill_flags[iFluxLongwave] = radiation_enabled ? 1 : 0;
        lane_fill_flags[iFluxPrecip]  = has_precip_input ? 1 : 0;
        lane_fill_flags[iFluxEvaporation]  = has_subgrid_moist ? 1 : 0;
    }
}


void
ATMSIM::FillCouplingStates (amrex::Vector<amrex::MultiFab*>& states,
                            double  ,
                            const amrex::MultiFab& interp_wgt_mf,
                            const amrex::iMultiFab& source_index_map,
                            int max_stencil_size,
                            const amrex::MultiFab* remap_dest_mask)
{
    using namespace amrex;

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        interp_wgt_mf.nComp() >= max_stencil_size &&
        source_index_map.nComp() >= 3 * max_stencil_size,
        "FillCouplingStates: driver remap stencil arrays have too few components for max_stencil_size.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        interp_wgt_mf.boxArray() == source_index_map.boxArray() &&
        interp_wgt_mf.DistributionMap() == source_index_map.DistributionMap(),
        "FillCouplingStates: the weight and index arrays disagree on layout.");

    constexpr Real default_pressure_pa = Real(101325.0);
    constexpr Real default_temp_k      = Real(288.15);
    constexpr Real default_wind_ms     = Real(0.0);

    const int lev   = 0;

    auto& cons = vars_next[lev][Vars::cons];
    auto& xvel = vars_next[lev][Vars::xvel];
    auto& yvel = vars_next[lev][Vars::yvel];

    const bool vapor_on  = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const bool radiation_enabled = HasActiveRadiation();

    amrex::ignore_unused(vapor_on, radiation_enabled);

    const auto& ba = cons.boxArray();
    const auto& dm = cons.DistributionMap();
    const auto& ba_plane_lev = ba2d[lev];
    const int klo = ba.minimalBox().smallEnd(2);

    const MultiFab* precip_source_mf = m_air_to_sea_precip_rate.get();
    if (precip_source_mf != nullptr && t_new[lev] > m_air_to_sea_precip_time) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_air_to_sea_precip_accum->boxArray() == ba_plane_lev &&
                                         m_air_to_sea_precip_accum->DistributionMap() == dm,
            "FillCouplingStates: the level-0 layout changed under the precipitation snapshot.");
        MultiFab accum_snapshot(ba_plane_lev, dm, 1, 0);
        SampleCouplingPrecip(accum_snapshot);
        const Real inv_interval = Real(1.0) / (t_new[lev] - m_air_to_sea_precip_time);
        for (MFIter mfi(accum_snapshot, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            auto const& now  = accum_snapshot.const_array(mfi);
            auto        prev = m_air_to_sea_precip_accum->array(mfi);
            auto        rate = m_air_to_sea_precip_rate->array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                rate(i,j,k) = amrex::max(Real(0.0), now(i,j,k) - prev(i,j,k)) * inv_interval;
                prev(i,j,k) = now(i,j,k);
            });
        }
        m_air_to_sea_precip_time = t_new[lev];
    }

    const bool use_flux_slots = (states.size() == nFluxSlots);
    if (use_flux_slots) {
        if (verbose) {
            amrex::Print() << "ATMSIM flux-pack: states.size()=" << states.size()
                           << " radiation_enabled=" << radiation_enabled
                           << " tau13_ptr=" << (Tau[lev][StressIndex::stress13_mf] != nullptr)
                           << " tau23_ptr=" << (Tau[lev][StressIndex::stress23_mf] != nullptr)
                           << " sfs_hfx3_ptr="
                           << (!subfilter_hfx3_lev.empty() && subfilter_hfx3_lev[lev] != nullptr)
                           << " sfs_q1fx3_ptr="
                           << (!subfilter_q1fx3_lev.empty() && subfilter_q1fx3_lev[lev] != nullptr)
                           << " rad_fluxes_ptr="
                           << (!rad_flux_mf.empty() && rad_flux_mf[lev] != nullptr)
                           << "\n";
            if (Tau[lev][StressIndex::stress13_mf] != nullptr) {
                PrintSlotSummary("tau13_src", *Tau[lev][StressIndex::stress13_mf]);
            }
            if (Tau[lev][StressIndex::stress23_mf] != nullptr) {
                PrintSlotSummary("tau23_src", *Tau[lev][StressIndex::stress23_mf]);
            }
            if (!subfilter_hfx3_lev.empty() && subfilter_hfx3_lev[lev] != nullptr) {
                PrintSlotSummary("SFS_hfx3_src", *subfilter_hfx3_lev[lev]);
            }
            if (!subfilter_q1fx3_lev.empty() && subfilter_q1fx3_lev[lev] != nullptr) {
                PrintSlotSummary("SFS_q1fx3_src", *subfilter_q1fx3_lev[lev]);
            }
            if (radiation_enabled) {
                PrintSlotSummary("rad_fluxes_swup_src", *rad_flux_mf[lev], 0);
                PrintSlotSummary("rad_fluxes_swdn_src", *rad_flux_mf[lev], 1);
                PrintSlotSummary("rad_fluxes_lwup_src", *rad_flux_mf[lev], 2);
                PrintSlotSummary("rad_fluxes_lwdn_src", *rad_flux_mf[lev], 3);
            }
        }


        auto gather_level0 = [&] (int ncomp, auto&& has, auto&& fill) {
            Vector<MultiFab> level_values(finest_level + 1);
            for (int l = 0; l <= finest_level; ++l) {
                if (has(l)) {
                    level_values[l].define(ba2d[l], dmap[l], ncomp, 0);
                    fill(l, level_values[l]);
                }
            }
            for (int l = finest_level; l > 0; --l) {
                if (level_values[l].ok() && level_values[l-1].ok()) {
                    const IntVect rr = refRatio(l - 1);
                    amrex::average_down(level_values[l], level_values[l-1], 0, ncomp,
                                        IntVect(AMREX_D_DECL(rr[0], rr[1], 1)));
                }
            }
            return std::move(level_values[0]);
        };

        const bool want_stress_east = iStressX < static_cast<int>(states.size()) && states[iStressX] != nullptr;
        const bool want_stress_north = iStressY < static_cast<int>(states.size()) && states[iStressY] != nullptr;
        if (want_stress_east || want_stress_north) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                Tau[lev][StressIndex::stress13_mf] != nullptr && Tau[lev][StressIndex::stress23_mf] != nullptr,
                "Flux-mode coupling of the surface stress requires Tau; enable diffusion or a sfc_layer bc");
            SetCouplerRotationFields();
            MultiFab stress_vec = gather_level0(2,
                [&] (int l) { return Tau[l][StressIndex::stress13_mf] != nullptr &&
                                     Tau[l][StressIndex::stress23_mf] != nullptr; },
                [&] (int l, MultiFab& out) {
                    FillEarthComponents(out, *Tau[l][StressIndex::stress13_mf], *Tau[l][StressIndex::stress23_mf], klo,
                                  nullptr, nullptr);
                });
            RotateToEarthFrame(stress_vec, m_grid_rotation_cos.get(), m_grid_rotation_sin.get());
            if (want_stress_east) {
                MultiFab stress_east(stress_vec, amrex::make_alias, 0, 1);
                StencilRemapInto(stress_east, *states[iStressX], interp_wgt_mf, source_index_map,
                                       max_stencil_size, remap_dest_mask);
                if (verbose) { PrintSlotSummary("tau_east_lane", *states[iStressX]); }
            }
            if (want_stress_north) {
                MultiFab stress_north(stress_vec, amrex::make_alias, 1, 1);
                StencilRemapInto(stress_north, *states[iStressY], interp_wgt_mf, source_index_map,
                                       max_stencil_size, remap_dest_mask);
                if (verbose) { PrintSlotSummary("tau_north_lane", *states[iStressY]); }
            }
        }

        auto has_sensible_flux = [&] (int l) {
            return l < static_cast<int>(subfilter_hfx3_lev.size()) && subfilter_hfx3_lev[l] != nullptr;
        };
        auto has_latent_flux = [&] (int l) {
            return l < static_cast<int>(subfilter_q1fx3_lev.size()) && subfilter_q1fx3_lev[l] != nullptr;
        };

        if (iSensibleFlux < static_cast<int>(states.size()) && states[iSensibleFlux] != nullptr &&
            has_sensible_flux(lev)) {
            MultiFab tmp = gather_level0(1, has_sensible_flux, [&] (int l, MultiFab& out) {
                for (MFIter mfi(out, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box bx = mfi.tilebox();
                    auto const& hfx = subfilter_hfx3_lev[l]->const_array(mfi);
                    auto t = out.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        t(i,j,k) = flux_unit_conversion::theta_flux_to_sensible_wm2(
                            hfx(i,j,klo));
                    });
                }
            });
            StencilRemapInto(tmp, *states[iSensibleFlux], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
            if (verbose) { PrintSlotSummary("SHflux_lane", *states[iSensibleFlux]); }
        }

        if (iLatentFlux < static_cast<int>(states.size()) && states[iLatentFlux] != nullptr &&
            has_latent_flux(lev)) {
            MultiFab tmp = gather_level0(1, has_latent_flux, [&] (int l, MultiFab& out) {
                for (MFIter mfi(out, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box bx = mfi.tilebox();
                    auto const& qfx = subfilter_q1fx3_lev[l]->const_array(mfi);
                    auto t = out.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        t(i,j,k) = flux_unit_conversion::moist_flux_to_latent_wm2(
                            qfx(i,j,klo));
                    });
                }
            });
            StencilRemapInto(tmp, *states[iLatentFlux], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
            if (verbose) { PrintSlotSummary("LHflux_lane", *states[iLatentFlux]); }
        }

        if (radiation_enabled) {
            if (iFluxShortwave < static_cast<int>(states.size()) && states[iFluxShortwave] != nullptr) {
                MultiFab tmp(ba_plane_lev, dm, 1, 0);
                for (MFIter mfi(tmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box bx = mfi.tilebox();
                    auto const& radiation_arr = rad_flux_mf[lev]->const_array(mfi);
                    auto t = tmp.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        t(i,j,k) = radiation_arr(i,j,k,1) - radiation_arr(i,j,k,0);
                    });
                }
                StencilRemapInto(tmp, *states[iFluxShortwave], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
                if (verbose) { PrintSlotSummary("SWrad_lane", *states[iFluxShortwave]); }
            }
            if (iFluxLongwave < static_cast<int>(states.size()) && states[iFluxLongwave] != nullptr) {
                MultiFab tmp(ba_plane_lev, dm, 1, 0);
                for (MFIter mfi(tmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box bx = mfi.tilebox();
                    auto const& radiation_arr = rad_flux_mf[lev]->const_array(mfi);
                    auto t = tmp.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        t(i,j,k) = radiation_arr(i,j,k,3) - radiation_arr(i,j,k,2);
                    });
                }
                StencilRemapInto(tmp, *states[iFluxLongwave], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
                if (verbose) { PrintSlotSummary("LWrad_lane", *states[iFluxLongwave]); }
            }
        }

        if (iFluxEvaporation < static_cast<int>(states.size()) && states[iFluxEvaporation] != nullptr &&
            has_latent_flux(lev)) {
            MultiFab tmp = gather_level0(1, has_latent_flux, [&] (int l, MultiFab& out) {
                for (MFIter mfi(out, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box bx = mfi.tilebox();
                    auto const& qfx = subfilter_q1fx3_lev[l]->const_array(mfi);
                    auto t = out.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        t(i,j,k) = qfx(i,j,klo);
                    });
                }
            });
            StencilRemapInto(tmp, *states[iFluxEvaporation], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
            if (verbose) { PrintSlotSummary("evap_lane", *states[iFluxEvaporation]); }
        }

        if (precip_source_mf != nullptr && states[iFluxPrecip] != nullptr) {
            StencilRemapInto(*precip_source_mf, *states[iFluxPrecip], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
            if (verbose) { PrintSlotSummary("rain_lane", *states[iFluxPrecip]); }
        }
        return;
    }

    if ((iZonalWind < static_cast<int>(states.size()) && states[iZonalWind] != nullptr) ||
        (iMeridWind < static_cast<int>(states.size()) && states[iMeridWind] != nullptr)) {

        SetCouplerRotationFields();
        MultiFab wind_vec(ba_plane_lev, dm, 2, 0);
        FillEarthComponents(wind_vec, xvel, yvel, klo,
                      m_grid_rotation_cos.get(), m_grid_rotation_sin.get());

        if (iZonalWind < static_cast<int>(states.size()) && states[iZonalWind] != nullptr) {
            MultiFab east_wind(wind_vec, amrex::make_alias, 0, 1);
            StencilRemapInto(east_wind, *states[iZonalWind], interp_wgt_mf, source_index_map,
                                   max_stencil_size, nullptr, default_wind_ms);
        }

        if (iMeridWind < static_cast<int>(states.size()) && states[iMeridWind] != nullptr) {
            MultiFab north_wind(wind_vec, amrex::make_alias, 1, 1);
            StencilRemapInto(north_wind, *states[iMeridWind], interp_wgt_mf, source_index_map,
                                   max_stencil_size, nullptr, default_wind_ms);
        }
    }

    if (iSurfPressure < static_cast<int>(states.size()) && states[iSurfPressure] != nullptr) {
        MultiFab tmp(ba_plane_lev, dm, 1, 0);
        for (MFIter mfi(tmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            auto const& c = cons.const_array(mfi);
            auto         t = tmp.array(mfi);
            if (vapor_on) {
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real qv = c(i,j,k,RhoMoist1_comp) / c(i,j,k,ConsDensity_comp);
                    t(i,j,k) = getPressureFromRhoTheta(c(i,j,k,RhoPotTemp_comp), qv);
                });
            } else {
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    t(i,j,k) = getPressureFromRhoTheta(c(i,j,k,RhoPotTemp_comp));
                });
            }
        }
        StencilRemapInto(tmp, *states[iSurfPressure], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask,
                               default_pressure_pa);
    }

    if (iAirTemp < static_cast<int>(states.size()) && states[iAirTemp] != nullptr) {
        MultiFab tmp(ba_plane_lev, dm, 1, 0);
        for (MFIter mfi(tmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            auto const& c = cons.const_array(mfi);
            auto         t = tmp.array(mfi);
            if (vapor_on) {
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    const Real qv = c(i,j,k,RhoMoist1_comp) / c(i,j,k,ConsDensity_comp);
                    t(i,j,k) = getTempFromRhoRhoTheta(c(i,j,k,ConsDensity_comp), c(i,j,k,RhoPotTemp_comp), qv);
                });
            } else {
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    t(i,j,k) = getTempFromRhoRhoTheta(c(i,j,k,ConsDensity_comp), c(i,j,k,RhoPotTemp_comp));
                });
            }
        }
        StencilRemapInto(tmp, *states[iAirTemp], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask,
                               default_temp_k);
    }

    if (vapor_on) {
        amrex::ignore_unused(iRH);
        if (iCloudFlag < static_cast<int>(states.size()) && states[iCloudFlag] != nullptr) {
            const int cloud_liq_idx = solveConfig.humid_indices.qc;
            const int cloud_ice_idx = solveConfig.humid_indices.qi;
            if (cloud_liq_idx != -1 || cloud_ice_idx != -1) {
                MultiFab tmp(ba_plane_lev, dm, 1, 0);
                const Real cf = amrex::max(Real(0.0), amrex::min(Real(1.0), cloud_coverage(0.0)));
                amrex::ignore_unused(cf);
                for (MFIter mfi(tmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box bx = mfi.tilebox();
                    auto const& c = cons.const_array(mfi);
                    auto t = tmp.array(mfi);
                    const int khi = ba.minimalBox().bigEnd(2);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                        int condensate_present = 0;
                        for (int kk = klo; kk <= khi; ++kk) {
                            const Real rho = c(i,j,kk,ConsDensity_comp);
                            const Real qc = (cloud_liq_idx != -1) ? c(i,j,kk,cloud_liq_idx) / rho : Real(0.0);
                            const Real qi = (cloud_ice_idx != -1) ? c(i,j,kk,cloud_ice_idx) / rho : Real(0.0);
                            if (qc + qi > Real(0.0)) { condensate_present = 1; break; }
                        }
                        t(i,j,k) = static_cast<Real>(condensate_present);
                    });
                }
                StencilRemapInto(tmp, *states[iCloudFlag], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
            }
        }
    }

    if (precip_source_mf != nullptr && iPrecipRate < static_cast<int>(states.size()) && states[iPrecipRate] != nullptr) {
        StencilRemapInto(*precip_source_mf, *states[iPrecipRate], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
    }

    if (radiation_enabled) {
        if (iShortwave < static_cast<int>(states.size()) && states[iShortwave] != nullptr) {
            MultiFab tmp(ba_plane_lev, dm, 1, 0);
            for (MFIter mfi(tmp, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                Box bx = mfi.tilebox();
                auto const& radiation_arr = rad_flux_mf[lev]->const_array(mfi);
                auto t = tmp.array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    t(i,j,k) = radiation_arr(i,j,k,1) - radiation_arr(i,j,k,0);
                });
            }
            StencilRemapInto(tmp, *states[iShortwave], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
        }
        if (iLongwave < static_cast<int>(states.size()) && states[iLongwave] != nullptr) {
            MultiFab tmp(ba_plane_lev, dm, 1, 0);
            tmp.ParallelCopy(*rad_flux_mf[lev], 3, 0, 1);
            StencilRemapInto(tmp, *states[iLongwave], interp_wgt_mf, source_index_map, max_stencil_size, remap_dest_mask);
        }
    }
}

void
ATMSIM::SetCouplerRotationFields ()
{
    if (!north_mf.empty() && !lon_fields.empty() && north_mf[0] != nullptr && lon_fields[0] != nullptr) {
        if (m_grid_rotation_cos == nullptr) {
            m_grid_rotation_cos = std::make_unique<amrex::MultiFab>();
            m_grid_rotation_sin = std::make_unique<amrex::MultiFab>();
        }
        if (!m_grid_rotation_cos->ok() || m_grid_rotation_cos->boxArray() != ba2d[0] ||
            m_grid_rotation_cos->DistributionMap() != dmap[0]) {
            for (auto* mf : {m_grid_rotation_cos.get(), m_grid_rotation_sin.get()}) {
                mf->clear();
                mf->define(ba2d[0], dmap[0], 1, 0);
            }
            fill_grid_angles(*m_grid_rotation_cos, *m_grid_rotation_sin,
                               *north_mf[0], *lon_fields[0], geom[0]);
        }
        return;
    }
    if (!m_warned_grid_no_geo) {
        m_warned_grid_no_geo = true;
        amrex::Print() << "ATMSIM has no geo_latitude and geo_longitude, so it takes its grid axes as u_drift "
                       << "and v_drift for the vectors it exchanges with the ocean_vel coupler."
                       << std::endl;
    }
}

void
ATMSIM::ImposeSeaSurfaceState (const amrex::Vector<amrex::MultiFab*>& state,
                             double time,
                             const amrex::iMultiFab* atmsim_coverage)
{
    if (solveConfig.couple_currents) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            state.size() > 2 && state[1] != nullptr && state[2] != nullptr,
            "sim.couple_currents is set, but the coupler supplied no surface current.");
        SurfaceBoundary* sfc_layer = m_SurfaceLayer[amrex::Orientation::zlo()].get();
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sfc_layer && sfc_layer->use_surface_drift(),
            "sim.couple_currents needs a surface layer at the z-low face.");
        SetCouplerRotationFields();
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        FetchOceanToAtmosSurfaceGrid(ba, dm);
        if (m_ocean_current_east == nullptr || m_ocean_current_east->boxArray() != ba ||
            m_ocean_current_east->DistributionMap() != dm) {
            m_ocean_current_east  = std::make_unique<amrex::MultiFab>(ba, dm, 1, 0);
            m_ocean_current_north = std::make_unique<amrex::MultiFab>(ba, dm, 1, 0);
            m_ocean_current_valid = std::make_unique<amrex::iMultiFab>(ba, dm, 1, 0);
        }
        auto copy_into = [&] (auto& dst, const auto& src) {
            if (src.boxArray() == dst.boxArray() && src.DistributionMap() == dst.DistributionMap()) {
                amrex::Copy(dst, src, 0, 0, 1, 0);
            } else {
                dst.ParallelCopy(src, 0, 0, 1);
            }
        };
        copy_into(*m_ocean_current_east, *state[1]);
        copy_into(*m_ocean_current_north, *state[2]);
        m_ocean_current_valid->setVal(0);
        if (atmsim_coverage != nullptr) {
            copy_into(*m_ocean_current_valid, *atmsim_coverage);
        }
        sfc_layer->update_coupled_surface_drift(0, *m_ocean_current_east,
                                                      *m_ocean_current_north,
                                                      m_ocean_current_valid.get(),
                                                      m_grid_rotation_cos.get(),
                                                      m_grid_rotation_sin.get());
        PropagateCurrentsToFiner();
    } else if (state.size() > 2 && state[1] != nullptr && state[2] != nullptr &&
               !m_warned_ocean_current_refused) {
        m_warned_ocean_current_refused = true;
        amrex::Print() << "ATMSIM::ImposeSeaSurfaceState was given a surface current but "
                       << "sim.couple_currents is not set; the current is being "
                       << "discarded and the surface stress uses the absolute wind."
                       << std::endl;
    }

    if (!solveConfig.use_coupled_sea) {
        if (!m_warned_ocean_sst_refused) {
            m_warned_ocean_sst_refused = true;
            amrex::Print() << "ATMSIM::ImposeSeaSurfaceState was called but "
                           << "sim.use_coupled_sea is not set; the ocean_vel SST is "
                           << "being discarded. Set sim.use_coupled_sea = 1."
                           << std::endl;
        }
        return;
    }

    if (state.empty() || state[0] == nullptr) { return; }

    if (m_ocean_surface_temp == nullptr) {
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        FetchOceanToAtmosSurfaceGrid(ba, dm);
        m_ocean_surface_temp       = std::make_unique<amrex::MultiFab> (ba, dm, 1, 0);
        m_ocean_surface_temp_valid = std::make_unique<amrex::iMultiFab>(ba, dm, 1, 0);
    }

    m_ocean_surface_temp_valid->setVal(0);
    m_ocean_surface_temp->ParallelCopy(*state[0], 0, 0, 1);
    if (atmsim_coverage != nullptr) {
        m_ocean_surface_temp_valid->ParallelCopy(*atmsim_coverage, 0, 0, 1);
    }

    if (m_SurfaceLayer[amrex::Orientation::zlo()]) {
        m_SurfaceLayer[amrex::Orientation::zlo()]->update_coupled_sea_ptr(
            0, m_ocean_surface_temp.get(), m_ocean_surface_temp_valid.get());
        PropagateSeaSurfaceTempToFiner();
    }

    if (m_ocean_surface_temp_screened && verbose < 2) { return; }
    m_ocean_surface_temp_screened = true;

    constexpr amrex::Real sea_temp_lo = amrex::Real(260.0);
    constexpr amrex::Real sea_temp_hi = amrex::Real(320.0);
    constexpr amrex::Real reduce_min_init = std::numeric_limits<amrex::Real>::max();
    constexpr amrex::Real reduce_max_init = std::numeric_limits<amrex::Real>::lowest();
    constexpr amrex::Long unset_index = std::numeric_limits<amrex::Long>::max();
    const amrex::Box domain = m_ocean_surface_temp->boxArray().minimalBox();
    const amrex::Long nx = domain.length(0);

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                     amrex::ReduceOpMin, amrex::ReduceOpMax, amrex::ReduceOpMin> ops;
    amrex::ReduceData<amrex::Long, amrex::Long, amrex::Long,
                      amrex::Real, amrex::Real, amrex::Long> data(ops);
    using Tuple = typename decltype(data)::Type;
    for (amrex::MFIter mfi(*m_ocean_surface_temp); mfi.isValid(); ++mfi) {
        const auto sea_temp_arr   = m_ocean_surface_temp->const_array(mfi);
        const auto sst_flag_padded_arr = m_ocean_surface_temp_valid->const_array(mfi);
        const auto lo = amrex::lbound(domain);
        ops.eval(mfi.validbox(), data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> Tuple
            {
                const amrex::Real v = sea_temp_arr(i,j,k);
                const bool covered = sst_flag_padded_arr(i,j,k) != 0;
                const bool bad = covered && !(v >= sea_temp_lo && v <= sea_temp_hi);
                const bool nan = covered && (v != v);
                const amrex::Long flat = amrex::Long(j - lo.y) * nx + amrex::Long(i - lo.x);
                return { covered ? amrex::Long(1) : amrex::Long(0),
                         bad ? amrex::Long(1) : amrex::Long(0),
                         nan ? amrex::Long(1) : amrex::Long(0),
                         covered ? v : reduce_min_init,
                         covered ? v : reduce_max_init,
                         bad ? flat : unset_index };
            });
    }
    auto r = data.value(ops);
    amrex::Long counts[3] = {amrex::get<0>(r), amrex::get<1>(r), amrex::get<2>(r)};
    amrex::Real covered_min = amrex::get<3>(r);
    amrex::Real covered_max = amrex::get<4>(r);
    amrex::Long first   = amrex::get<5>(r);
    amrex::ParallelDescriptor::ReduceLongSum(counts, 3);
    amrex::ParallelDescriptor::ReduceRealMin(covered_min);
    amrex::ParallelDescriptor::ReduceRealMax(covered_max);
    amrex::ParallelDescriptor::ReduceLongMin(first);
    const amrex::Long n_covered = counts[0];
    const amrex::Long bad_count   = counts[1];
    const amrex::Long n_undefined   = counts[2];

    if (n_covered == 0) {
        amrex::Print() << "Coupled SST apply at t=" << time
                       << " s: no ATMSIM cell has an ocean_vel upwind_value; the lower-boundary "
                       << "SST/TSK data stands everywhere." << std::endl;
        return;
    }
    amrex::Print() << "Coupled SST apply at t=" << time
                   << " s: covered " << n_covered << " of " << m_ocean_surface_temp->boxArray().numPts()
                   << " surface cells, min/max over covered = "
                   << covered_min << " / " << covered_max << " K" << std::endl;

    const bool worse = covered_min < m_warned_ocean_sst_lo || covered_max > m_warned_ocean_sst_hi ||
                       n_undefined > m_warned_ocean_sst_nan_count;
    if (bad_count > 0 && worse) {
        m_warned_ocean_sst_lo = std::min(m_warned_ocean_sst_lo, covered_min);
        m_warned_ocean_sst_hi = std::max(m_warned_ocean_sst_hi, covered_max);
        m_warned_ocean_sst_nan_count = std::max(m_warned_ocean_sst_nan_count, n_undefined);

        const amrex::IntVect ex(domain.smallEnd(0) + static_cast<int>(first % nx),
                                domain.smallEnd(1) + static_cast<int>(first / nx), 0);
        const auto here = amrex::get_cell_data(*m_ocean_surface_temp, ex);
        amrex::Real example_value = here.empty() ? std::numeric_limits<amrex::Real>::max() : here[0];
        amrex::ParallelDescriptor::ReduceRealMin(example_value);

        amrex::Print() << "WARNING: coupled SST at t=" << time << " s outside [" << sea_temp_lo
                       << ", " << sea_temp_hi << "] K on " << bad_count << " of " << n_covered
                       << " covered cells (" << n_undefined << " NaN; min/max " << covered_min << " / "
                       << covered_max << " K; e.g. ATMSIM (" << ex[0] << "," << ex[1] << ") = "
                       << example_value << " K)." << std::endl;
    }
}
