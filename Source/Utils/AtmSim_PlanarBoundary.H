#ifndef ATMSIM_SURFACE_PROJECTOR_H_
#define ATMSIM_SURFACE_PROJECTOR_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IndexType.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <memory>

class SurfaceProjector
{
public:
    void define (const amrex::BoxArray& ba3d,
                 const amrex::BoxArray& ba2d,
                 const amrex::DistributionMapping& dm,
                 int surface_plane_index,
                 bool at_low_face = true,
                 int normal_axis = 2);

    void fill (amrex::MultiFab& mf, const amrex::Periodicity& period);

    void fix_outside_domain (amrex::MultiFab& mf, const amrex::Geometry& geom);

    void collect_surface (const amrex::MultiFab& mf, amrex::MultiFab& dst,
                         int scomp, int dcomp, int ncomp) const;

    [[nodiscard]] const amrex::BoxArray& surf_boxes () const { return m_boundary_boxarray; }

    [[nodiscard]] const amrex::DistributionMapping& surf_dm () const { return m_boundary_distmap; }

    [[nodiscard]] const amrex::Vector<int>& surface_plane_index () const { return m_src_box_ids; }

    [[nodiscard]] AMREX_GPU_HOST
    bool has_surface_source (const int sheet_index) const
    {
        return std::binary_search(m_src_box_ids.begin(), m_src_box_ids.end(), sheet_index);
    }

private:
    amrex::MultiFab& buffer (const amrex::MultiFab& mf);

    struct Buffer
    {
        amrex::IndexType ixtype;
        int ncomp;
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        amrex::Vector<const amrex::MultiFab*> sources;
        std::unique_ptr<amrex::MultiFab> mf;
    };

    struct EdgeBands
    {
        amrex::BoxArray plane_ba;
        amrex::DistributionMapping plane_dm;
        amrex::IntVect ngrow;
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        amrex::Vector<int> owner;
        amrex::Vector<amrex::IntVect> shift;
        amrex::Vector<std::unique_ptr<amrex::MultiFab>> bufs;
    };

    EdgeBands& edge_bands (const amrex::MultiFab& mf, const amrex::Geometry& geom);

    int m_plane_count{0};
    amrex::BoxArray m_boundary_boxarray;
    amrex::DistributionMapping m_boundary_distmap;
    amrex::Vector<int> m_src_box_ids;
    amrex::Vector<Buffer> m_work_pool;
    amrex::Vector<EdgeBands> m_edge_slices;
};

std::unique_ptr<amrex::MultiFab>
clone_ground_plane (const amrex::MultiFab& src, int klo);

void
accumulate_column_sum (amrex::MultiFab& mf, int comp, int ncomp);

#endif
