
#ifndef ATMSIM_STL_SDF_H_
#define ATMSIM_STL_SDF_H_

#include <AMReX_EB_STL_utils.H>
#include <AMReX_EB2_IF_Base.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>

#include <cmath>
#include <type_traits>
#include <string>
#include <memory>
#include <numeric>

class StlSdfEvaluator : public amrex::GPUable
{
public:
    AMREX_GPU_HOST_DEVICE inline
    amrex::Real operator() (AMREX_D_DECL(amrex::Real x,
                                        amrex::Real y,
                                        amrex::Real z)) const noexcept
    {
        using namespace amrex;

        Real x_cell_coord = (x - m_lower_corner[0]) / m_grid_spacing[0] - 0.5;
        Real y_cell_coord = (y - m_lower_corner[1]) / m_grid_spacing[1] - 0.5;
        Real z_cell_coord = (z - m_lower_corner[2]) / m_grid_spacing[2] - 0.5;

        int i = static_cast<int>(std::floor(x_cell_coord));
        int j = static_cast<int>(std::floor(y_cell_coord));
        int k = static_cast<int>(std::floor(z_cell_coord));

        if (!m_stored_box.contains(IntVect(AMREX_D_DECL(i, j, k))) ||
            !m_stored_box.contains(IntVect(AMREX_D_DECL(i + 1, j + 1, k + 1)))) {
            return -1.0;
        }

        Real wx = x_cell_coord - static_cast<Real>(i);
        Real wy = y_cell_coord - static_cast<Real>(j);
        Real wz = z_cell_coord - static_cast<Real>(k);

        auto const& arr = m_sdf_array;

        Real corner_sdf_000 = arr(i, j, k);
        Real corner_sdf_100 = arr(i + 1, j, k);
        Real corner_sdf_010 = arr(i, j + 1, k);
        Real corner_sdf_110 = arr(i + 1, j + 1, k);
        Real corner_sdf_001 = arr(i, j, k + 1);
        Real corner_sdf_101 = arr(i + 1, j, k + 1);
        Real corner_sdf_011 = arr(i, j + 1, k + 1);
        Real corner_sdf_111 = arr(i + 1, j + 1, k + 1);

        Real line_sdf_00 = corner_sdf_000 * (1.0 - wx) + corner_sdf_100 * wx;
        Real line_sdf_01 = corner_sdf_001 * (1.0 - wx) + corner_sdf_101 * wx;
        Real line_sdf_10 = corner_sdf_010 * (1.0 - wx) + corner_sdf_110 * wx;
        Real line_sdf_11 = corner_sdf_011 * (1.0 - wx) + corner_sdf_111 * wx;

        Real phi_0 = line_sdf_00 * (1.0 - wy) + line_sdf_10 * wy;
        Real specific_1 = line_sdf_01 * (1.0 - wy) + line_sdf_11 * wy;

        Real phi = phi_0 * (1.0 - wz) + specific_1 * wz;

        return -phi;
    }

    AMREX_GPU_HOST_DEVICE inline
    amrex::Real operator() (const amrex::RealArray& p) const noexcept
    {
        return this->operator()(AMREX_D_DECL(p[0], p[1], p[2]));
    }

private:
    friend class StlSdfBuilder;

    amrex::Box m_stored_box;

    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_lower_corner;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_grid_spacing;

    amrex::Array4<const amrex::Real> m_sdf_array;
};

static_assert(std::is_trivially_copyable_v<StlSdfEvaluator>,
              "The building_mask evaluator must be copyable into GPU kernels");

class StlSdfBuilder
{
public:
    StlSdfBuilder (std::string const& stl_file,
                 amrex::Real scale,
                 amrex::Array<amrex::Real, 3> const& center,
                 int reverse_normal,
                 amrex::Geometry const& geom)
        : m_geom(geom)
    {
        using namespace amrex;

        m_stl_reader.setBVHOptimization(true);
        m_stl_reader.read_stl_file(stl_file, scale, center, reverse_normal);

        Box const& domain = geom.Domain();
        IntVect ghost_width(2);

        Box padded_domain_box = domain;
        padded_domain_box.grow(ghost_width);

        BoxArray ba(padded_domain_box);
        ba.maxSize(32);
        DistributionMapping dm(ba);

        MultiFab sdf_partitioned(ba, dm, 1, ghost_width);

        m_stl_reader.fillSignedDistance(sdf_partitioned, ghost_width, geom);


        int nprocs = ParallelDescriptor::NProcs();
        Vector<Box> boxes(nprocs, padded_domain_box);
        BoxList bl;
        for (const auto& bx : boxes) {
            bl.push_back(bx);
        }
        BoxArray ba_per_rank(std::move(bl));

        Vector<int> pmap(nprocs);
        std::iota(pmap.begin(), pmap.end(), 0);
        DistributionMapping dm_per_rank(std::move(pmap));

        m_sdf_multifab = std::make_shared<MultiFab>(ba_per_rank, dm_per_rank, 1, 0);

        IntVect dst_nghost(0);
        m_sdf_multifab->ParallelCopy(sdf_partitioned, 0, 0, 1, ghost_width, dst_nghost);

        m_evaluator.m_stored_box = padded_domain_box;

        const Real* domain_lo_ptr = geom.ProbLo();
        const Real* cell_size_ptr = geom.CellSize();
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            m_evaluator.m_lower_corner[d] = domain_lo_ptr[d];
            m_evaluator.m_grid_spacing[d] = cell_size_ptr[d];
        }

        for (MFIter mfi(*m_sdf_multifab); mfi.isValid(); ++mfi) {
            m_evaluator.m_sdf_array = (*m_sdf_multifab)[mfi].const_array();
            break;
        }
    }

    StlSdfEvaluator getEvaluator () const& noexcept { return m_evaluator; }
    StlSdfEvaluator getEvaluator () const&& = delete;

protected:
    amrex::Geometry m_geom;

    amrex::STLtools m_stl_reader;

    std::shared_ptr<amrex::MultiFab> m_sdf_multifab;

    StlSdfEvaluator m_evaluator;
};

#endif
