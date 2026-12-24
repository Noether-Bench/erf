#include <ATMSIMPC.H>
#include <AtmSimPCParticleToMesh.H>
#include <ATMSIM_TerrainCoordMap.H>
#include <AMReX_ParticleLocator.H>


using namespace amrex;

namespace {
    struct AtmSimPCLevelGeom {
        GpuArray<Real,AMREX_SPACEDIM> plo;
        GpuArray<Real,AMREX_SPACEDIM> dxi;
        int k_max;
        int ref_ratio;
    };
}

void ATMSIMPC::particleMassDensity ( MultiFab&        a_mf,
                          const MultiFab&  a_nodal_z_coords,
                          const int&       a_lev,
                          const int&       a_comp ) const
{
    BL_PROFILE("ATMSIMPC::particleMassDensity()");
    AtmSimPCParticleToMesh(a_mf, a_nodal_z_coords, a_lev, a_comp,
        [=] AMREX_GPU_DEVICE (const ATMSIMPC::ParticleTileType::ConstParticleTileDataType& ptd, int i) {
            return ptd.m_rdata[AtmSimParticlesRealIdx::mass][i];
        });
}

void ATMSIMPC::CountPerLevelAndBorder (int a_highest_lev)
{
    BL_PROFILE("ATMSIMPC::CountPerLevelAndBorder()");

    amrex::Vector<Long> counts_per_lev(a_highest_lev + 1, 0);
    for (int lev = 0; lev <= a_highest_lev; lev++) {
        counts_per_lev[lev] = NumberOfParticlesAtLevel(lev, true, true);
    }
    for (int lev = 0; lev <= a_highest_lev; lev++) {
        ParallelDescriptor::ReduceLongSum(counts_per_lev[lev]);
    }

    amrex::Print() << "[" << m_name << "] Particle counts per level (after Redistribute): ";
    for (int lev = 0; lev <= a_highest_lev; lev++) {
        amrex::Print() << "L" << lev << "=" << counts_per_lev[lev];
        if (lev < a_highest_lev) { amrex::Print() << " "; }
    }
    amrex::Print() << "\n";

    if (a_highest_lev < 2) { return; }

    const int mid_lev = 1;
    iMultiFab covered_cell_mask = amrex::makeFineMask(ParticleBoxArray(mid_lev), ParticleDistributionMap(mid_lev),
                                               IntVect(0), ParticleBoxArray(mid_lev + 1), m_gdb->refRatio(mid_lev),
                                               m_gdb->Geom(mid_lev).periodicity(), 1, 0);

    const amrex::Geometry& geom1 = m_gdb->Geom(mid_lev);
    const auto plo = geom1.ProbLoArray();
    const auto dxi = geom1.InvCellSizeArray();
    const amrex::Box& domain1 = geom1.Domain();

    Long border_count = 0;
    for (ParIterType pti(*this, mid_lev); pti.isValid(); ++pti) {
        const auto& aos = ParticlesAt(mid_lev, pti).GetArrayOfStructs();
        const int np = aos.numParticles();
        if (np == 0) { continue; }

        const amrex::Box& box = pti.validbox();
        amrex::Array4<int const> const& mask_arr = covered_cell_mask.const_array(pti);
        auto* p_pbox = aos().data();

        ReduceOps<ReduceOpSum> reduce_op;
        ReduceData<Long> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

        reduce_op.eval(np, reduce_data,
            [=] AMREX_GPU_DEVICE (int i) -> ReduceTuple
            {
                auto const& p = p_pbox[i];
                if (p.id() <= 0) { return {0L}; }
                int ix = static_cast<int>(amrex::Math::floor((p.pos(0) - plo[0]) * dxi[0]))
                         + domain1.smallEnd(0);
                int iy = static_cast<int>(amrex::Math::floor((p.pos(1) - plo[1]) * dxi[1]))
                         + domain1.smallEnd(1);
                int iz = static_cast<int>(amrex::Math::floor((p.pos(AMREX_SPACEDIM-1) - plo[AMREX_SPACEDIM-1])
                                                              * dxi[AMREX_SPACEDIM-1]))
                         + domain1.smallEnd(2);
                iz = amrex::max(domain1.smallEnd(2), amrex::min(iz, domain1.bigEnd(2)));
                amrex::IntVect iv(AMREX_D_DECL(ix, iy, iz));
                if (box.contains(iv) && mask_arr(iv) == 1) {
                    return {1L};
                }
                return {0L};
            });
        border_count += amrex::get<0>(reduce_data.value(reduce_op));
    }
    ParallelDescriptor::ReduceLongSum(border_count);

    amrex::Print() << "[" << m_name << "] Level-1 halo particle count (cells not covered by L2): " << border_count
                   << " (L1 total=" << counts_per_lev[1] << ")\n";
}

void ATMSIMPC::RelocateOutOfRangeParticles (int a_lev)
{
    BL_PROFILE("ATMSIMPC::RelocateOutOfRangeParticles()");
    AMREX_ALWAYS_ASSERT(a_lev > 0);

    ParticleLocator<DenseBins<Box>> fine_locator;
    fine_locator.build(ParticleBoxArray(a_lev), m_gdb->Geom(a_lev));
    auto fine_grid_assignor = fine_locator.getGridAssignor();

    int target_grid_lev0 = 0;
    {
        const int current_rank = ParallelDescriptor::MyProc();
        const auto& dm0 = ParticleDistributionMap(0);
        for (int i = 0; i < static_cast<int>(dm0.size()); i++) {
            if (dm0[i] == current_rank) { target_grid_lev0 = i; break; }
        }
    }
    DefaultAssignor default_assignor;

    for (ParIterType pti(*this, a_lev); pti.isValid(); ++pti) {
        auto& src_tile = ParticlesAt(a_lev, pti);
        auto& aos = src_tile.GetArrayOfStructs();
        auto* p_pbox = aos().data();
        const int np = aos.numParticles();
        if (np == 0) { continue; }

        Gpu::DeviceVector<int> out_of_range_mask(np);
        auto* mask_ptr = out_of_range_mask.data();
        ParallelFor(np, [=] AMREX_GPU_DEVICE (int i)
        {
            auto& p = p_pbox[i];
            if (p.id() <= 0) { mask_ptr[i] = 0; return; }
            const int grd = fine_grid_assignor(p, 0, default_assignor).first;
            mask_ptr[i] = (grd < 0) ? 1 : 0;
        });

        ReduceOps<ReduceOpSum> reduce_op;
        ReduceData<int> reduce_data(reduce_op);
        using TT = typename decltype(reduce_data)::Type;
        reduce_op.eval(np, reduce_data,
            [=] AMREX_GPU_DEVICE (int i) -> TT { return {mask_ptr[i]}; });
        const int out_of_range_count = amrex::get<0>(reduce_data.value(reduce_op));
        if (out_of_range_count == 0) { continue; }

        ParticleTileType scratch_tile;
        scratch_tile.define(NumRuntimeRealComps(), NumRuntimeIntComps());
        scratch_tile.resize(out_of_range_count);
        [[maybe_unused]] int nc = amrex::filterParticles(scratch_tile, src_tile, mask_ptr,
                                                         int(0), int(0), np);
        AMREX_ASSERT(nc == out_of_range_count);

        auto& dst_tile = DefineAndReturnParticleTile(0, target_grid_lev0, 0);
        const auto dst_start = static_cast<int>(dst_tile.numParticles());
        dst_tile.resize(dst_start + out_of_range_count);
        amrex::copyParticles(dst_tile, scratch_tile, int(0), dst_start, out_of_range_count);

        ParallelFor(np, [=] AMREX_GPU_DEVICE (int i) {
            if (mask_ptr[i]) { p_pbox[i].id() = -1; }
        });
        Gpu::synchronize();
    }

    Redistribute(0, 0);
    Redistribute(a_lev, a_lev);
}

void ATMSIMPC::ConvertCoordToHeight (const Vector<std::unique_ptr<MultiFab>>& a_nodal_z_coords)
{
    BL_PROFILE("ATMSIMPC::ConvertCoordToHeight()");
    const int finest = finestLevel();
    for (int lev = 0; lev <= finest; lev++) {
        if (!a_nodal_z_coords[lev]) { continue; }
        const Geometry& geom = m_gdb->Geom(lev);
        const auto plo = geom.ProbLoArray();
        const auto dxi = geom.InvCellSizeArray();
        for (ParIterType pti(*this, lev); pti.isValid(); ++pti) {
            const int grid = pti.index();
            auto& aos = ParticlesAt(lev, pti).GetArrayOfStructs();
            const int np = aos.numParticles();
            if (np == 0) { continue; }
            auto* p_pbox = aos().data();
            auto zheight_fn = (*a_nodal_z_coords[lev])[grid].array();
            ParallelFor(np, [=] AMREX_GPU_DEVICE (int i)
            {
                ParticleType& p = p_pbox[i];
                if (p.id() <= 0) { return; }
                p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                    ATMSIM::ParticleCoordMap::height_from_zeta(static_cast<Real>(p.pos(0)), static_cast<Real>(p.pos(1)),
                                                  static_cast<Real>(p.pos(AMREX_SPACEDIM-1)),
                                                  plo, dxi, zheight_fn));
            });
        }
    }
}

void ATMSIMPC::ConvertHeightToCoord (const Vector<std::unique_ptr<MultiFab>>& a_nodal_z_coords)
{
    BL_PROFILE("ATMSIMPC::ConvertHeightToCoord()");
    const int finest = finestLevel();
    for (int lev = 0; lev <= finest; lev++) {
        if (!a_nodal_z_coords[lev]) { continue; }
        const Geometry& geom = m_gdb->Geom(lev);
        const auto plo = geom.ProbLoArray();
        const auto dxi = geom.InvCellSizeArray();
        const Box& dom = geom.Domain();
        const int k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);
        for (ParIterType pti(*this, lev); pti.isValid(); ++pti) {
            const int grid = pti.index();
            auto& aos = ParticlesAt(lev, pti).GetArrayOfStructs();
            const int np = aos.numParticles();
            if (np == 0) { continue; }
            auto* p_pbox = aos().data();
            auto zheight_fn = (*a_nodal_z_coords[lev])[grid].array();
            ParallelFor(np, [=] AMREX_GPU_DEVICE (int i)
            {
                ParticleType& p = p_pbox[i];
                if (p.id() <= 0) { return; }
                p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                    ATMSIM::ParticleCoordMap::coord_from_height(static_cast<Real>(p.pos(0)), static_cast<Real>(p.pos(1)),
                                                  static_cast<Real>(p.pos(AMREX_SPACEDIM-1)),
                                                  plo, dxi, zheight_fn, k_max));
            });
        }
    }
}


