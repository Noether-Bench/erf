#include <AMReX.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_Reduce.H>

#include "ATMSIM_EBALTypeMaps.H"
#include "ATMSIM_SimplifiedEBAL.H"

using namespace amrex;

EBALTypeTables
make_ebal_type_tables ()
{
    EBALTypeTables t;
    for (int c = 1; c < EBALTypeTables::soil_row_count; ++c) {
        const LandSoilParams* p = soil_category_params(c);
        EBALSoilColumnParams& s = t.soil[c];
        s.wilt_mois_ref = p->soil_wilt_limit;
        s.fc = p->ref_moisture;
        s.max_soil_water = p->max_soil_water;
        s.bb = p->bb;
        s.sat_matric_pot = p->sat_matric_pot;
        s.quartz_frac = p->quartz_frac;
        s.storage_at_sat = ebal_soil_class_curve_sat(c);
        s.usable = (p->ref_moisture > p->soil_wilt_limit) ? 1 : 0;
    }
    for (int c = 1; c < EBALTypeTables::veg_row_count; ++c) {
        const LandVegetationParams* p = vegetation_category_params(c);
        EBALVegetationColumnParams& v = t.veg[c];
        v.stoma_res_min = p->stoma_res_min;
        v.stoma_res_max = p->stoma_res_max;
        v.rgl = p->rgl;
        v.opt_temp = p->opt_temp;
        v.hs = p->hs;
        v.z0 = p->z0;
        v.valid = 1;
        v.canopy_present = vegetation_has_canopy(*p) ? 1 : 0;
    }
    return t;
}

EBALTypeTablesOnDevice::EBALTypeTablesOnDevice ()
    : m_table_records(1)
{
    const EBALTypeTables host = make_ebal_type_tables();
    Gpu::copy(Gpu::hostToDevice, &host, &host + 1, m_table_records.begin());
}

EBALTypeCounts
ebal_type_counts (const iMultiFab* soil, const iMultiFab* veg_type_map, const iMultiFab& land_flag_map)
{
    constexpr int ns = EBALTypeTables::soil_row_count;
    constexpr int nv = EBALTypeTables::veg_row_count;
    Gpu::DeviceVector<Long> counts(ns + nv, Long(0));
    Long* const p = counts.data();
    for (const iMultiFab* m : {soil, veg_type_map}) {
        AMREX_ALWAYS_ASSERT(!m || (m->boxArray() == land_flag_map.boxArray() &&
                                   m->DistributionMap() == land_flag_map.DistributionMap()));
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(land_flag_map, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto mask = land_flag_map.const_array(mfi);
        const auto s = soil ? soil->const_array(mfi) : Array4<const int>{};
        const auto v = veg_type_map ? veg_type_map->const_array(mfi) : Array4<const int>{};
        const bool has_soil_map = (soil != nullptr);
        const bool has_veg_map = (veg_type_map != nullptr);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (mask(i, j, k) < 1) { return; }
            if (has_soil_map) {
                const int c = s(i, j, k);
                HostDevice::Atomic::Add(p + ((c >= 1 && c < ns) ? c : 0), Long(1));
            }
            if (has_veg_map) {
                const int c = v(i, j, k);
                HostDevice::Atomic::Add(p + ns + ((c >= 1 && c < nv) ? c : 0), Long(1));
            }
        });
    }

    Vector<Long> host(ns + nv);
    Gpu::copyAsync(Gpu::deviceToHost, counts.begin(), counts.end(), host.begin());
    Gpu::streamSynchronize();
    EBALTypeCounts out;
    for (int c = 0; c < ns; ++c) { out.soil[c] = host[c]; }
    for (int c = 0; c < nv; ++c) { out.veg[c] = host[ns + c]; }
    return out;
}

EBALAbovePorosity
ebal_above_porosity (const MultiFab& q, const iMultiFab& soil, const iMultiFab* land_flag_map)
{
    const EBALTypeTablesOnDevice device_table_copy;
    const EBALTypeTables* const tables = device_table_copy.data();
    ReduceOps<ReduceOpSum, ReduceOpMax> reduce_op;
    ReduceData<Long, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    AMREX_ALWAYS_ASSERT(soil.boxArray() == q.boxArray() && soil.DistributionMap() == q.DistributionMap());
    AMREX_ALWAYS_ASSERT(!land_flag_map || (land_flag_map->boxArray() == q.boxArray() &&
                                       land_flag_map->DistributionMap() == q.DistributionMap()));
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(q, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto moisture_arr = q.const_array(mfi);
        const auto s_arr = soil.const_array(mfi);
        const auto field_view_arr = land_flag_map ? land_flag_map->const_array(mfi) : Array4<const int>{};
        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
        {
            if (field_view_arr && field_view_arr(i, j, k) < 1) { return {Long(0), Real(0.0)}; }
            const EBALSoilColumnParams& sp = tables->soil_row_for(s_arr(i, j, k));
            const Real excess = moisture_arr(i, j, k) - sp.max_soil_water;
            if (!sp.usable || !(excess > Real(0.0))) { return {Long(0), Real(0.0)}; }
            return {Long(1), excess};
        });
    }
    const ReduceTuple result = reduce_data.value(reduce_op);
    EBALAbovePorosity out;
    out.map_col_total = amrex::get<0>(result);
    out.peak_excess = amrex::get<1>(result);
    return out;
}

MultiFab
ebal_rough_map (const iMultiFab& veg_type_map, const iMultiFab& land_flag_map, Real vegetated_area_fraction)
{
    AMREX_ALWAYS_ASSERT(veg_type_map.boxArray() == land_flag_map.boxArray() &&
                        veg_type_map.DistributionMap() == land_flag_map.DistributionMap());
    const IntVect ng = amrex::min(veg_type_map.nGrowVect(), land_flag_map.nGrowVect());
    MultiFab z0(veg_type_map.boxArray(), veg_type_map.DistributionMap(), 1, ng);
    const EBALTypeTablesOnDevice device_table_copy;
    const EBALTypeTables* const tables = device_table_copy.data();
    const Real soil_roughness_length = land_soil_roughness;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(z0, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.growntilebox(ng);
        const auto v = veg_type_map.const_array(mfi);
        const auto m = land_flag_map.const_array(mfi);
        const auto out = z0.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            out(i, j, k) = (m(i, j, k) < 1)
                ? Real(-1.0)
                : ebal_column_roughness(tables->veg_row_for(v(i, j, k)), vegetated_area_fraction, soil_roughness_length);
        });
    }
    Gpu::streamSynchronize();
    return z0;
}
