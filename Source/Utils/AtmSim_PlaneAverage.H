#ifndef ATMSIM_PlaneMeanReducer_H
#define ATMSIM_PlaneMeanReducer_H

#include "AMReX_Gpu.H"
#include "AMReX_iMultiFab.H"
#include "AMReX_MultiFab.H"
#include "AMReX_GpuContainers.H"
#include "AtmSim_DirectionSelector.H"
#include "AtmSim_NumConst.H"


class PlaneMeanReducer {
public:
    AMREX_FORCE_INLINE
    explicit PlaneMeanReducer (const amrex::MultiFab* src_field,
                           amrex::Geometry geom_in,
                           int avg_dir,
                           amrex::IntVect extra_ghost_cells=amrex::IntVect{0});
    PlaneMeanReducer () = delete;
    ~PlaneMeanReducer () = default;

    AMREX_FORCE_INLINE
    void operator() ();

    [[nodiscard]] AMREX_FORCE_INLINE
    amrex::Real interp_line_value (amrex::Real x, int comp) const;

    void set_output_digits (int p) { m_precision = p; }

    [[nodiscard]] amrex::Real dx () const { return m_line.dx; }
    [[nodiscard]] amrex::Real xlo () const { return m_line.lo; }

    [[nodiscard]] int axis () const { return m_avg_plane; }
    [[nodiscard]] int level () const { return m_level; }
    [[nodiscard]] int ncomp () const { return m_ncomp; }
    [[nodiscard]] int plane_cell_count () const { return m_plane_cell_count; }
    [[nodiscard]] int profile_cell_count () const { return m_line.ncell; }

    [[nodiscard]] const amrex::Vector<amrex::Real>& mean_profile () const
    {
        return m_line_values;
    }

    AMREX_FORCE_INLINE
    void mean_profile (int comp, amrex::Gpu::HostVector<amrex::Real>& line_values_out);

    [[nodiscard]] const amrex::Vector<amrex::Real>& line_positions () const
    {
        return m_line_coord;
    }

    [[nodiscard]] const amrex::MultiFab& field () const { return *m_field; }

protected:
    int m_ncomp;

    amrex::Vector<amrex::Real> m_line_values;

    amrex::Vector<amrex::Real> m_line_coord;

    struct LineAxis {
        amrex::Real lo;
        amrex::Real dx;
        int ncell;
    };
    LineAxis m_line;

    int m_plane_cell_count;

    int m_precision = 4;
    const int m_level = 0;

    const amrex::MultiFab* m_field;
    amrex::Geometry m_geom;
    const int m_avg_plane;
    amrex::IntVect m_extra_ghost_cells = amrex::IntVect{0};
    amrex::IntVect m_ixtype;

public:
    template <typename AxisKind>
    AMREX_FORCE_INLINE
    void do_plane_averages (const AxisKind& index_selector, const amrex::MultiFab& mfab);
};


PlaneMeanReducer::PlaneMeanReducer (const amrex::MultiFab* src_field,
                            amrex::Geometry geom_in,
                            int avg_dir,
                            amrex::IntVect extra_ghost_cells)
    : m_field(src_field), m_geom(geom_in), m_avg_plane(avg_dir), m_extra_ghost_cells(extra_ghost_cells)
{
    AMREX_ALWAYS_ASSERT(m_avg_plane >= 0 && m_avg_plane < AMREX_SPACEDIM);

    m_line.lo = m_geom.ProbLo(m_avg_plane);
    m_line.dx = m_geom.CellSize(m_avg_plane);
    m_ncomp  = m_field->nComp();
    m_ixtype = m_field->boxArray().ixType().toIntVect();

    amrex::Box domain = m_geom.Domain();
    m_extra_ghost_cells = std::min(src_field->nGrowVect(),m_extra_ghost_cells);
    domain.grow(avg_dir, m_extra_ghost_cells[avg_dir]);

    amrex::IntVect dom_lo(domain.loVect());
    amrex::IntVect dom_hi(domain.hiVect());

    m_line.ncell = dom_hi[m_avg_plane] - dom_lo[m_avg_plane] + 1 + m_ixtype[m_avg_plane];

    m_plane_cell_count = 1;
    auto period = m_geom.periodicity();
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
      int periodic_pad = (!period.isPeriodic(i)) ? 1 : 0;
       if (i != m_avg_plane) m_plane_cell_count *= (dom_hi[i] - dom_lo[i] + 1 + periodic_pad*m_ixtype[i]);
    }

    m_line_values.resize(static_cast<size_t>(m_line.ncell) * m_ncomp, zero);
    m_line_coord.resize(m_line.ncell);

    for (int i = 0; i < m_line.ncell; ++i) {
       m_line_coord[i] = m_line.lo + (i + half_value) * m_line.dx;
    }
}

amrex::Real
PlaneMeanReducer::interp_line_value (amrex::Real x, int comp) const
{
    AMREX_ALWAYS_ASSERT(comp >= 0 && comp < m_ncomp);

    amrex::Real c = zero;
    int ind = 0;

    if (x > m_line.lo + half_value * m_line.dx) {
        ind = static_cast<int>(floor((x - m_line.lo) / m_line.dx - half_value));
        const amrex::Real x1 = m_line.lo + (ind + half_value) * m_line.dx;
        c = (x - x1) / m_line.dx;
    }

    if (ind + 1 >= m_line.ncell) {
        ind = m_line.ncell - 2;
        c = one;
    }

    AMREX_ALWAYS_ASSERT(ind >= 0 && ind + 1 < m_line.ncell);

    return m_line_values[m_ncomp * ind + comp] * (one - c) +
           m_line_values[m_ncomp * (ind + 1) + comp] * c;
}

void
PlaneMeanReducer::mean_profile (int comp, amrex::Gpu::HostVector<amrex::Real>& line_values_out)
{
    AMREX_ALWAYS_ASSERT(comp >= 0 && comp < m_ncomp);

    for (int i = 0; i < m_line.ncell; i++) {
        line_values_out[i] = m_line_values[m_ncomp * i + comp];
    }
}

void
PlaneMeanReducer::operator() ()
{
    std::fill(m_line_values.begin(), m_line_values.end(), zero);
    switch (m_avg_plane) {
    case 0:
        do_plane_averages(AxisX(), *m_field);
        break;
    case 1:
        do_plane_averages(AxisY(), *m_field);
        break;
    case 2:
        do_plane_averages(AxisZ(), *m_field);
        break;
    default:
        amrex::Abort("axis must be equal to 0, 1, or 2");
        break;
    }
}

template <typename AxisKind>
void
PlaneMeanReducer::do_plane_averages (const AxisKind& index_selector, const amrex::MultiFab& mfab)
{
    amrex::Vector<amrex::Real> line_count_host(m_line.ncell,zero);
    amrex::AsyncArray<amrex::Real> line_count_dev(line_count_host.data(), line_count_host.size());
    amrex::AsyncArray<amrex::Real> line_sum_dev(m_line_values.data(), m_line_values.size());
    amrex::Real* line_count_ptr  = line_count_dev.data();
    amrex::Real* line_sum_ptr = line_sum_dev.data();
    const int ncomp = m_ncomp;

    amrex::Box domain = amrex::convert(m_geom.Domain(),m_ixtype);

    int offset = m_extra_ghost_cells[m_avg_plane];

    std::unique_ptr<amrex::iMultiFab> mask = OwnerMask(*m_field, m_geom.periodicity());
    const int axis = m_avg_plane;

    for (amrex::MFIter mfi(mfab); mfi.isValid(); ++mfi) {
        const amrex::Box valid = mfi.validbox();
        const int vlo = valid.smallEnd(axis);
        const int vhi = valid.bigEnd(axis);
        amrex::Box vbx  = valid;
        if (vbx.smallEnd(m_avg_plane) == domain.smallEnd(m_avg_plane)) { vbx.growLo(m_avg_plane,offset); }
        if (vbx.bigEnd  (m_avg_plane) == domain.bigEnd  (m_avg_plane)) { vbx.growHi(m_avg_plane,offset); }
        amrex::Box pbx = XyPlaneBox<AxisKind>(vbx, amrex::IntVect(0));

        const amrex::Array4<const amrex::Real>& patch_arr  = mfab.const_array(mfi);
        const amrex::Array4<const int        >& mask_arr = mask->const_array(mfi);

        amrex::ParallelFor(amrex::Gpu::KernelInfo().setReduction(true), pbx, [=]
                    AMREX_GPU_DEVICE( int p_i, int p_j, int p_k,
                                      amrex::Gpu::Handler const& handler) noexcept
        {
            amrex::Box lbx = LineBox<AxisKind>(vbx, amrex::IntVect{p_i, p_j, p_k});

            for (int k = lbx.smallEnd(2); k <= lbx.bigEnd(2); ++k) {
                for (int j = lbx.smallEnd(1); j <= lbx.bigEnd(1); ++j) {
                    for (int i = lbx.smallEnd(0); i <= lbx.bigEnd(0); ++i) {
                        int ind = index_selector.selectIndex(i, j, k) + offset;
                        amrex::IntVect iv{i, j, k};
                        iv[axis] = amrex::min(amrex::max(iv[axis], vlo), vhi);
                        amrex::Real fac = (mask_arr(iv)) ? one : zero;
                        amrex::Gpu::deviceReduceSum(&line_count_ptr[ind], fac, handler);
                        for (int n = 0; n < ncomp; ++n) {
                            amrex::Gpu::deviceReduceSum(&line_sum_ptr[ncomp * ind + n],
                                                        patch_arr(i, j, k, n) * fac, handler);
                        }
                    }
                }
            }
        });
    }

    line_count_dev.copyToHost(line_count_host.data(), line_count_host.size());
    line_sum_dev.copyToHost(m_line_values.data(), m_line_values.size());
    amrex::ParallelDescriptor::ReduceRealSum(line_count_host.data(), line_count_host.size());
    amrex::ParallelDescriptor::ReduceRealSum(m_line_values.data(), m_line_values.size());
    amrex::Vector<int> line_has_data(m_line.ncell);
    int empty_line_count = 0;
    for (int ind(0); ind<m_line.ncell; ++ind) {
        line_has_data[ind] = (line_count_host[ind] > zero);
        if (line_has_data[ind]) {
            for (int n(0); n<ncomp; ++n) {
                m_line_values[ncomp*ind + n] /= line_count_host[ind];
            }
        } else {
            ++empty_line_count;
        }
    }

    if (empty_line_count == m_line.ncell) {
        amrex::Abort("PlaneMeanReducer: no cells were found in any plane");
    }

    if (empty_line_count > 0) {
        for (int ind(1); ind<m_line.ncell; ++ind) {
            if (!line_has_data[ind] && line_has_data[ind-1]) {
                for (int n(0); n<ncomp; ++n) {
                    m_line_values[ncomp*ind + n] = m_line_values[ncomp*(ind-1) + n];
                }
                line_has_data[ind] = 1;
            }
        }
        for (int ind(m_line.ncell-2); ind>=0; --ind) {
            if (!line_has_data[ind] && line_has_data[ind+1]) {
                for (int n(0); n<ncomp; ++n) {
                    m_line_values[ncomp*ind + n] = m_line_values[ncomp*(ind+1) + n];
                }
                line_has_data[ind] = 1;
            }
        }
    }

    amrex::Real peak_line_count = zero;
    for (int ind(0); ind<m_line.ncell; ++ind) { peak_line_count = amrex::max(peak_line_count,line_count_host[ind]); }
    m_plane_cell_count = static_cast<int>(peak_line_count);
}
#endif
