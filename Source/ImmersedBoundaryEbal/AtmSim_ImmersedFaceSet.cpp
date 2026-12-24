#include "AtmSim_ImmersedFaceSet.H"
#include "AtmSim_IBEBALSolar.H"
#include "ATMSIM_IBEBALSlab.H"
#include "ATMSIM_IBEBALBalance.H"
#include "ATMSIM_IBEBAL_WallFunction.H"
#include <ATMSIM_CanopyRadForcing.H>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_Constants.H>
#include <AtmSim_MOSTStress.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Gpu.H>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <AMReX_BoxList.H>
#include <AMReX_ParallelReduce.H>

using namespace amrex;

namespace {

struct HostFieldView
{
#ifdef AMREX_USE_GPU
    FArrayBox fab;
    explicit HostFieldView (const FArrayBox& d) : fab(d.box(), d.nComp(), The_Pinned_Arena())
    {
        Gpu::dtoh_memcpy_async(fab.dataPtr(), d.dataPtr(), d.size() * sizeof(Real));
        Gpu::streamSynchronize();
    }
    Array4<const Real> array () const { return fab.const_array(); }
#else
    const FArrayBox* fab;
    explicit HostFieldView (const FArrayBox& d) : fab(&d) {}
    Array4<const Real> array () const { return fab->const_array(); }
#endif
};

template <class T>
void upload (Gpu::DeviceVector<T>& d, const std::vector<T>& h)
{
    d.resize(h.size());
    if (h.empty()) { return; }
    Gpu::copy(Gpu::hostToDevice, h.begin(), h.end(), d.begin());
}

template <class T>
void fill (Gpu::DeviceVector<T>& d, size_t n, T value)
{
    std::vector<T> h(n, value);
    upload(d, h);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real cell_specific_humidity (const Array4<const Real>& c, int i, int j, int k, int vap_comp_index) noexcept
{
    return (vap_comp_index >= 0) ? amrex::max(Real(0.0), c(i, j, k, vap_comp_index) / c(i, j, k, ConsDensity_comp)) : Real(0.0);
}

struct HostIndexGrid
{
    Box box;
    std::vector<int> v;
    HostIndexGrid (const Box& b, int value) : box(b), v(static_cast<size_t>(b.numPts()), value) {}
    explicit HostIndexGrid (const IArrayBox& fab) : box(fab.box()), v(static_cast<size_t>(fab.box().numPts()))
    {
        AMREX_ALWAYS_ASSERT(fab.nComp() == 1);
        Gpu::copy(Gpu::deviceToHost, fab.dataPtr(), fab.dataPtr() + v.size(), v.begin());
        Gpu::streamSynchronize();
    }
    Array4<int> array () noexcept { return Array4<int>(v.data(), amrex::begin(box), amrex::end(box), 1); }
    Array4<const int> array () const noexcept { return Array4<const int>(v.data(), amrex::begin(box), amrex::end(box), 1); }
    void upload (IArrayBox& fab) const
    {
        AMREX_ALWAYS_ASSERT(fab.box() == box);
        Gpu::copy(Gpu::hostToDevice, v.begin(), v.end(), fab.dataPtr());
        Gpu::streamSynchronize();
    }
};

struct HostColumnSpan
{
    FArrayBox fab;
    explicit HostColumnSpan (const Box& box) : fab(box, 2, The_Pinned_Arena()) { fab.setVal<RunOn::Host>(0.0); }
    Array4<Real> array () { return fab.array(); }
    void upload (FArrayBox& dst) const
    {
        AMREX_ALWAYS_ASSERT(dst.box() == fab.box() && dst.nComp() == 2);
        Gpu::copy(Gpu::hostToDevice, fab.dataPtr(), fab.dataPtr() + fab.size(), dst.dataPtr());
        Gpu::streamSynchronize();
    }
};

template <class T>
std::vector<T> replicate_to_ranks (const std::vector<T>& mine)
{
#ifdef AMREX_USE_MPI
    const int np = ParallelDescriptor::NProcs();
    std::vector<int> counts(np, 0), displs(np, 0);
    const int n = static_cast<int>(mine.size());
    BL_MPI_REQUIRE(MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, ParallelDescriptor::Communicator()));
    Long total = 0;
    for (int r = 0; r < np; ++r) { displs[r] = static_cast<int>(total); total += counts[r]; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total < Long(std::numeric_limits<int>::max()), "sim.ibebal: too many entries to gather");
    std::vector<T> all(static_cast<size_t>(total));
    BL_MPI_REQUIRE(MPI_Allgatherv(mine.data(), n, ParallelDescriptor::Mpi_typemap<T>::type(),
                                  all.data(), counts.data(), displs.data(), ParallelDescriptor::Mpi_typemap<T>::type(),
                                  ParallelDescriptor::Communicator()));
    return all;
#else
    return mine;
#endif
}

BoxArray project_to_columns (const BoxArray& ba, const Box& domain)
{
    BoxList bl = ba.boxList();
    for (Box& b : bl) { b.setRange(2, domain.smallEnd(2), 1); }
    BoxArray cba(std::move(bl));
    std::vector<std::pair<int, Box>> isects;
    for (int n = 0; n < static_cast<int>(cba.size()); ++n) {
        cba.intersections(cba[n], isects);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isects.size() == 1,
            "sim.ibebal: the level's grids are split in z, so a column spans several boxes; keep amr.no_box_split_dir = 2 (the default)");
    }
    return cba;
}

}

void
ImmersedFaceSet::build (const MultiFab& solid_mask, const Geometry& geom, const MultiFab* z_phys_nd)
{
    const Box& domain = geom.Domain();
    const int nx  = domain.length(0);
    const int ny  = domain.length(1);
    const int ilo = domain.smallEnd(0);
    const int jlo = domain.smallEnd(1);
    const int klo = domain.smallEnd(2);
    const auto dx = geom.CellSizeArray();
    const auto plo = geom.ProbLoArray();
    const Real face_area[3] = { dx[1] * dx[2], dx[0] * dx[2], dx[0] * dx[1] };
    m_geom = geom;
    m_cells_x = nx; m_cells_y = ny; m_cells_z = domain.length(2);
    m_domain_low = domain.smallEnd();
    m_x_origin = plo[0]; m_y_origin = plo[1];
    for (int d = 0; d < 3; ++d) { m_grid_spacing[d] = dx[d]; }
    m_periodic_x = geom.isPeriodic(0); m_periodic_y = geom.isPeriodic(1);
    m_surface_z = plo[2];

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(solid_mask.nGrowVect().min() >= 1,
                                     "sim.ibebal: the solid_mask needs at least one ghost cell");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(Long(nx) * ny < Long(std::numeric_limits<int>::max()),
                                     "sim.ibebal: the level has more columns than an int can label");

    const BoxArray column_layout = project_to_columns(solid_mask.boxArray(), domain);
    m_column_top_index.define(column_layout, solid_mask.DistributionMap(), 1, IntVect(AMREX_D_DECL(1, 1, 0)));
    m_column_top_index.setVal(-1);
    m_column_heights.define(column_layout, solid_mask.DistributionMap(), 2, IntVect(AMREX_D_DECL(1, 1, 0)));
    m_column_heights.setVal(plo[2]);

    std::vector<int>  h_i, h_j, h_k, h_face_axis, h_face_sign, h_neighbor_i, h_neighbor_j;
    std::vector<Real> h_face_area, h_face_x, h_face_y, h_face_z, h_first_height, h_surface_z, h_normal_x, h_normal_y, h_normal_z;
    const BoxArray& level_layout = solid_mask.boxArray();
    Long outside_count = 0;
    Long first_solid_idx = std::numeric_limits<Long>::max();
    auto foreign_solid_neighbor = [&] (const Array4<const Real>& b, const Box& vbox, const Box& fbox, const IntVect& nb) {
        if (vbox.contains(nb) || !fbox.contains(nb) || b(nb) < 0.5) { return false; }
        IntVect nbw = nb;
        for (int dp = 0; dp < 2; ++dp) {
            if (!geom.isPeriodic(dp)) { continue; }
            const int period_lo = domain.smallEnd(dp), period_len = domain.length(dp);
            nbw[dp] = period_lo + ((nbw[dp] - period_lo) % period_len + period_len) % period_len;
        }
        if (level_layout.contains(nbw)) { return false; }
        const IntVect r = nbw - domain.smallEnd();
        first_solid_idx = std::min(first_solid_idx,
                                 (Long(r[0]) * domain.length(1) + r[1]) * domain.length(2) + r[2]);
        ++outside_count;
        return true;
    };

    const bool periodic[3] = { geom.isPeriodic(0), geom.isPeriodic(1), geom.isPeriodic(2) };
    m_fab_face_offsets.clear();
    for (MFIter mfi(solid_mask); mfi.isValid(); ++mfi) {
        m_fab_face_offsets.push_back(static_cast<int>(h_i.size()));
        const Box& bx = mfi.validbox();
        const HostFieldView hf(solid_mask[mfi]);
        auto const& b = hf.array();
        std::unique_ptr<HostFieldView> hz;
        if (z_phys_nd) { hz = std::make_unique<HostFieldView>((*z_phys_nd)[mfi]); }
        const auto zn = hz ? hz->array() : Array4<const Real>{};
        auto node_height = [&] (int i, int j, int k) -> Real {
            return hz ? zn(i,j,k) : Real(plo[2] + (k-klo)*dx[2]);
        };
        auto corner_avg_z = [&] (int i, int j, int k) -> Real {
            return Real(0.25) * (node_height(i,j,k) + node_height(i+1,j,k)
                               + node_height(i,j+1,k) + node_height(i+1,j+1,k));
        };
        const Box& fbox = Box(b);
        IArrayBox& cfab = m_column_top_index[mfi];
        HostIndexGrid top(cfab.box(), -1);
        auto const& t = top.array();
        HostColumnSpan heights(cfab.box());
        auto const& h = heights.array();
        const auto lo = lbound(bx);
        const auto hi = ubound(bx);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!hz || zn.begin[2] <= klo,
            "sim.ibebal: physical node heights must include the ground of every building column");
        for (int j = lo.y; j <= hi.y; ++j) {
        for (int i = lo.x; i <= hi.x; ++i) {
            h(i,j,klo,0) = corner_avg_z(i,j,klo);
            h(i,j,klo,1) = h(i,j,klo,0);
        }}
        for (int k = lo.z; k <= hi.z; ++k) {
        for (int j = lo.y; j <= hi.y; ++j) {
        for (int i = lo.x; i <= hi.x; ++i) {
            if (b(i, j, k) >= 0.5) {
                t(i, j, klo) = std::max(t(i, j, klo), k - klo);
                h(i,j,klo,1) = corner_avg_z(i,j,k+1);
                for (int d = 0; d < 3; ++d) {
                    for (int s = -1; s <= 1; s += 2) {
                        IntVect nb(i, j, k);
                        nb[d] += s;
                        if (!periodic[d] && !domain.contains(nb)) { continue; }
                        foreign_solid_neighbor(b, bx, fbox, nb);
                    }
                }
                continue;
            }
            for (int d = 0; d < 3; ++d) {
                for (int s = -1; s <= 1; s += 2) {
                    IntVect nb(i, j, k);
                    nb[d] += s;
                    if (!fbox.contains(nb)) { continue; }
                    if (!periodic[d] && !domain.contains(nb)) { continue; }
                    if (b(nb) < 0.5) { continue; }
                    if (foreign_solid_neighbor(b, bx, fbox, nb)) { continue; }
                    h_i.push_back(i); h_j.push_back(j); h_k.push_back(k);
                    h_face_axis.push_back(d); h_face_sign.push_back(s);
                    Real c[3] = { Real(plo[0] + (i - ilo + 0.5) * dx[0]),
                                  Real(plo[1] + (j - jlo + 0.5) * dx[1]), Real(0.0) };
                    Real n[3] = {0.0, 0.0, 0.0};
                    n[d] = -static_cast<Real>(s);
                    if (d == 0) {
                        const int fi = i + (s > 0);
                        c[0] += Real(0.5) * s * dx[0];
                        c[2] = Real(0.25) * (node_height(fi,j,k) + node_height(fi,j+1,k)
                                           + node_height(fi,j,k+1) + node_height(fi,j+1,k+1));
                        h_face_area.push_back(dx[1] * Real(0.5) *
                            (node_height(fi,j,k+1) + node_height(fi,j+1,k+1)
                           - node_height(fi,j,k) - node_height(fi,j+1,k)));
                    } else if (d == 1) {
                        const int fj = j + (s > 0);
                        c[1] += Real(0.5) * s * dx[1];
                        c[2] = Real(0.25) * (node_height(i,fj,k) + node_height(i+1,fj,k)
                                           + node_height(i,fj,k+1) + node_height(i+1,fj,k+1));
                        h_face_area.push_back(dx[0] * Real(0.5) *
                            (node_height(i,fj,k+1) + node_height(i+1,fj,k+1)
                           - node_height(i,fj,k) - node_height(i+1,fj,k)));
                    } else {
                        const int fk = k + (s > 0);
                        c[2] = corner_avg_z(i,j,fk);
                        const Real gx = Real(0.5) * (node_height(i+1,j,fk) + node_height(i+1,j+1,fk)
                                                     - node_height(i,j,fk) - node_height(i,j+1,fk)) / dx[0];
                        const Real gy = Real(0.5) * (node_height(i,j+1,fk) + node_height(i+1,j+1,fk)
                                                     - node_height(i,j,fk) - node_height(i+1,j,fk)) / dx[1];
                        const Real norm = std::sqrt(Real(1.0) + gx*gx + gy*gy);
                        n[0] = static_cast<Real>(s) * gx / norm;
                        n[1] = static_cast<Real>(s) * gy / norm;
                        n[2] = -static_cast<Real>(s) / norm;
                        h_face_area.push_back(face_area[2] * norm);
                    }
                    h_face_x.push_back(c[0]); h_face_y.push_back(c[1]); h_face_z.push_back(c[2]);
                    h_normal_x.push_back(n[0]); h_normal_y.push_back(n[1]); h_normal_z.push_back(n[2]);
                    h_first_height.push_back(d == 2 ? Real(0.5) * (corner_avg_z(i,j,k+1) - corner_avg_z(i,j,k)) * std::abs(n[2])
                                              : Real(0.5) * dx[d]);
                    h_surface_z.push_back(corner_avg_z(nb[0],nb[1],klo));
                    h_neighbor_i.push_back(nb[0]); h_neighbor_j.push_back(nb[1]);
                }
            }
        }}}
        top.upload(cfab);
        heights.upload(m_column_heights[mfi]);
    }
    m_fab_face_offsets.push_back(static_cast<int>(h_i.size()));
    m_num_faces = static_cast<int>(h_i.size());
    m_column_top_index.FillBoundary(geom.periodicity());
    m_column_heights.FillBoundary(geom.periodicity());
    m_min_view_extent = ibebal::hemisphere_min_vertical_cos(m_ibebal_config.view_az_bins, m_ibebal_config.view_el_bins);
    const Real umax = (m_ibebal_config.view_el_bins - Real(0.5)) / m_ibebal_config.view_el_bins;
    const Real cmax = std::sqrt(Real(1.0) - umax), smax = std::sqrt(umax);
    for (size_t n = 0; n < h_face_axis.size(); ++n) {
        if (h_face_axis[n] != 2) { continue; }
        const Real nz = std::abs(h_normal_z[n]);
        const Real shallow = cmax*nz - smax*std::sqrt(h_normal_x[n]*h_normal_x[n] + h_normal_y[n]*h_normal_y[n]);
        m_min_view_extent = std::min(m_min_view_extent, std::max(Real(0.0), shallow));
    }
    ParallelDescriptor::ReduceRealMin(m_min_view_extent);

    {
        Long outside_count_all = outside_count;
        Long first_solid_global = first_solid_idx;
        ParallelDescriptor::ReduceLongSum(outside_count_all);
        ParallelDescriptor::ReduceLongMin(first_solid_global);
        if (outside_count_all > 0) {
            const Long nyz = Long(domain.length(1)) * domain.length(2);
            const int fi = static_cast<int>(first_solid_global / nyz);
            const int fj = static_cast<int>((first_solid_global / domain.length(2)) % domain.length(1));
            const int fk = static_cast<int>(first_solid_global % domain.length(2));
            std::ostringstream os;
            os << "sim.ibebal: level " << m_lev << " has " << outside_count_all
               << " cell faces against solid cells outside its grids (the first solid one at x = "
               << plo[0] + (fi + 0.5) * dx[0] << " m, y = " << plo[1] + (fj + 0.5) * dx[1]
               << " m, z = " << plo[2] + (fk + 0.5) * dx[2] << " m)";
            Print() << "WARNING: " << os.str()
                    << "; IBSEB models only faces inside this level's grids."
                       " Shadows outside the grids use the coarser level's building map."
                       " An omitted face supplies no sensible heat to the atmosphere on either level:"
                       " the refined level has no face source, and averaging down replaces the coarse"
                       " source beneath the refined grids. Per-building reports and face CSV files"
                       " include only the subgrid_rate part of the building.\n";
        }
    }

    m_top_iface_index = -1;
    for (int n = 0; n < m_num_faces; ++n) {
        m_top_iface_index = std::max(m_top_iface_index, h_k[n] - domain.smallEnd(2) + ((h_face_axis[n] != 2 || h_face_sign[n] > 0) ? 1 : 0));
    }
    ParallelDescriptor::ReduceIntMax(m_top_iface_index);

    m_surface_z   = m_column_heights.min(0);
    m_column_ceiling = m_column_heights.max(1);

    std::vector<HostIndexGrid> top_indices;
    std::vector<HostFieldView> fab_heights;
    std::vector<Box> fab_valid_boxes;
    for (MFIter mfi(m_column_top_index); mfi.isValid(); ++mfi) {
        top_indices.emplace_back(m_column_top_index[mfi]);
        fab_heights.emplace_back(m_column_heights[mfi]);
        fab_valid_boxes.push_back(mfi.validbox());
    }
    const int nfab = static_cast<int>(top_indices.size());
    AMREX_ALWAYS_ASSERT(nfab + 1 == static_cast<int>(m_fab_face_offsets.size()));
    {
        std::vector<Real> h_bld_height(h_i.size());
        for (int li = 0; li < nfab; ++li) {
            auto const& t = top_indices[li].array();
            auto const& h = fab_heights[li].array();
            for (int n = m_fab_face_offsets[li]; n < m_fab_face_offsets[li + 1]; ++n) {
                const int kt = t(h_neighbor_i[n], h_neighbor_j[n], klo);
                h_bld_height[n] = (kt >= 0) ? h(h_neighbor_i[n], h_neighbor_j[n], klo, 1)
                                           - h(h_neighbor_i[n], h_neighbor_j[n], klo, 0) : 0.0;
            }
        }
        upload(d_mixing_depth, h_bld_height);
    }

    m_building_labels.define(column_layout, solid_mask.DistributionMap(), 1, IntVect(AMREX_D_DECL(1, 1, 0)));
    m_building_labels.setVal(0);
    std::vector<std::vector<int>> cell_piece_index(nfab);
    std::vector<std::vector<int>> piece_tags(nfab);
    auto label_of_cell = [=] (int i, int j) { return (i - ilo) * ny + (j - jlo) + 1; };
    for (int li = 0; li < nfab; ++li) {
        const Box& vb = fab_valid_boxes[li];
        auto const& t = top_indices[li].array();
        const auto lo = lbound(vb);
        const int lx = vb.length(0), ly = vb.length(1);
        auto idx = [=] (int i, int j) { return (j - lo.y) * lx + (i - lo.x); };
        std::vector<int>& piece = cell_piece_index[li];
        piece.assign(static_cast<size_t>(lx) * ly, -1);
        std::vector<int> stack;
        for (int i = lo.x; i < lo.x + lx; ++i) {
            for (int j = lo.y; j < lo.y + ly; ++j) {
                if (t(i, j, klo) < 0 || piece[idx(i, j)] >= 0) { continue; }
                const int p = static_cast<int>(piece_tags[li].size());
                int lab = label_of_cell(i, j);
                piece[idx(i, j)] = p;
                stack.clear();
                stack.push_back(idx(i, j));
                while (!stack.empty()) {
                    const int q = stack.back(); stack.pop_back();
                    const int qi = lo.x + q % lx, qj = lo.y + q / lx;
                    lab = std::min(lab, label_of_cell(qi, qj));
                    const int ni[4] = {qi - 1, qi + 1, qi, qi};
                    const int nj[4] = {qj, qj, qj - 1, qj + 1};
                    for (int n = 0; n < 4; ++n) {
                        if (!vb.contains(IntVect(ni[n], nj[n], klo))) { continue; }
                        const int r = idx(ni[n], nj[n]);
                        if (t(ni[n], nj[n], klo) >= 0 && piece[r] < 0) {
                            piece[r] = p;
                            stack.push_back(r);
                        }
                    }
                }
                piece_tags[li].push_back(lab);
            }
        }
    }
    auto store_labels = [&] (const std::vector<std::vector<int>>& value) {
        int li = 0;
        for (MFIter mfi(m_building_labels); mfi.isValid(); ++mfi, ++li) {
            IArrayBox& fab = m_building_labels[mfi];
            HostIndexGrid L(fab.box(), 0);
            auto const& a = L.array();
            const Box& vb = fab_valid_boxes[li];
            const auto lo = lbound(vb);
            const int lx = vb.length(0), ly = vb.length(1);
            for (int j = lo.y; j < lo.y + ly; ++j) {
                for (int i = lo.x; i < lo.x + lx; ++i) {
                    const int p = cell_piece_index[li][(j - lo.y) * lx + (i - lo.x)];
                    if (p >= 0) { a(i, j, klo) = value[li][p]; }
                }
            }
            L.upload(fab);
        }
        m_building_labels.FillBoundary(geom.periodicity());
    };
    int label_rounds = 0;
    for (;;) {
        store_labels(piece_tags);
        ++label_rounds;
        bool changed = false;
        int li = 0;
        for (MFIter mfi(m_building_labels); mfi.isValid(); ++mfi, ++li) {
            const HostIndexGrid L(m_building_labels[mfi]);
            auto const& a = L.array();
            const Box& vb = fab_valid_boxes[li];
            const auto lo = lbound(vb);
            const auto hi = ubound(vb);
            const int lx = vb.length(0);
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    if (i != lo.x && i != hi.x && j != lo.y && j != hi.y) { continue; }
                    const int p = cell_piece_index[li][(j - lo.y) * lx + (i - lo.x)];
                    if (p < 0) { continue; }
                    const int ni[4] = {i - 1, i + 1, i, i};
                    const int nj[4] = {j, j, j - 1, j + 1};
                    for (int n = 0; n < 4; ++n) {
                        const IntVect nb(ni[n], nj[n], klo);
                        if (vb.contains(nb) || !L.box.contains(nb)) { continue; }
                        const int g = a(nb);
                        if (g > 0 && g < piece_tags[li][p]) { piece_tags[li][p] = g; changed = true; }
                    }
                }
            }
        }
        ParallelDescriptor::ReduceBoolOr(changed);
        if (!changed) { break; }
    }
    std::vector<int> global_labels;
    {
        std::set<int> mine;
        for (const auto& pl : piece_tags) { mine.insert(pl.begin(), pl.end()); }
        const std::vector<int> local_labels(mine.begin(), mine.end());
        global_labels = replicate_to_ranks(local_labels);
        std::sort(global_labels.begin(), global_labels.end());
        global_labels.erase(std::unique(global_labels.begin(), global_labels.end()), global_labels.end());
    }
    m_num_buildings = static_cast<int>(global_labels.size());
    std::vector<std::vector<int>> piece_bld_id(nfab);
    for (int li = 0; li < nfab; ++li) {
        for (int lab : piece_tags[li]) {
            const auto it = std::lower_bound(global_labels.begin(), global_labels.end(), lab);
            AMREX_ALWAYS_ASSERT(it != global_labels.end() && *it == lab);
            piece_bld_id[li].push_back(static_cast<int>(it - global_labels.begin()) + 1);
        }
    }
    store_labels(piece_bld_id);
    std::vector<int> h_bld_id(m_num_faces);
    {
        int li = 0;
        for (MFIter mfi(m_building_labels); mfi.isValid(); ++mfi, ++li) {
            const HostIndexGrid L(m_building_labels[mfi]);
            auto const& a = L.array();
            for (int n = m_fab_face_offsets[li]; n < m_fab_face_offsets[li + 1]; ++n) {
                h_bld_id[n] = a(h_neighbor_i[n], h_neighbor_j[n], klo);
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(h_bld_id[n] >= 1, "sim.ibebal: a face's solid neighbor has no building id");
            }
        }
    }
    m_building_col_count.assign(m_num_buildings + 1, 0);
    m_building_ilo.assign(m_num_buildings + 1, std::numeric_limits<int>::max()); m_building_ihi.assign(m_num_buildings + 1, std::numeric_limits<int>::min());
    m_building_jlo.assign(m_num_buildings + 1, std::numeric_limits<int>::max()); m_building_jhi.assign(m_num_buildings + 1, std::numeric_limits<int>::min());
    for (int li = 0; li < nfab; ++li) {
        const Box& vb = fab_valid_boxes[li];
        const auto lo = lbound(vb);
        const int lx = vb.length(0), ly = vb.length(1);
        for (int j = lo.y; j < lo.y + ly; ++j) {
            for (int i = lo.x; i < lo.x + lx; ++i) {
                const int p = cell_piece_index[li][(j - lo.y) * lx + (i - lo.x)];
                if (p < 0) { continue; }
                const int bb = piece_bld_id[li][p];
                m_building_col_count[bb] += 1;
                m_building_ilo[bb] = std::min(m_building_ilo[bb], i); m_building_ihi[bb] = std::max(m_building_ihi[bb], i);
                m_building_jlo[bb] = std::min(m_building_jlo[bb], j); m_building_jhi[bb] = std::max(m_building_jhi[bb], j);
            }
        }
    }
    ParallelDescriptor::ReduceLongSum(m_building_col_count.data(), m_num_buildings + 1);
    ParallelDescriptor::ReduceIntMin(m_building_ilo.data(), m_num_buildings + 1); ParallelDescriptor::ReduceIntMax(m_building_ihi.data(), m_num_buildings + 1);
    ParallelDescriptor::ReduceIntMin(m_building_jlo.data(), m_num_buildings + 1); ParallelDescriptor::ReduceIntMax(m_building_jhi.data(), m_num_buildings + 1);
    m_to_root_building.resize(m_num_buildings + 1);
    for (int b = 0; b <= m_num_buildings; ++b) { m_to_root_building[b] = b; }
    top_indices.clear();
    cell_piece_index.clear();

    build_ray_lookup({});
    if (m_ibebal_config.debug) {
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " building_mask labeled in " << label_rounds << " exchange round(s)\n";
    }
    if (m_lev == 0) { warn_fixed_sun_below_ground(); }

    std::vector<Long> nd(3, 0);
    std::vector<Long> bn(m_num_buildings + 1, 0);
    std::vector<Real> ba(m_num_buildings + 1, 0.0);
    Real area = 0.0;
    for (int n = 0; n < m_num_faces; ++n) {
        nd[h_face_axis[n]] += 1;
        bn[h_bld_id[n]] += 1;
        ba[h_bld_id[n]] += h_face_area[n];
        area += h_face_area[n];
    }
    ParallelDescriptor::ReduceLongSum(nd.data(), 3);
    ParallelDescriptor::ReduceLongSum(bn.data(), m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(ba.data(), m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(area);
    for (int d = 0; d < 3; ++d) { m_num_faces_dir[d] = nd[d]; }
    m_building_face_count = bn;
    m_building_area  = ba;
    m_total_area = area;

    const size_t nf = static_cast<size_t>(m_num_faces);
    upload(d_i, h_i); upload(d_j, h_j); upload(d_k, h_k);
    upload(d_face_dir, h_face_axis); upload(d_face_side, h_face_sign); upload(d_building_id, h_bld_id);
    upload(d_face_area, h_face_area);
    upload(d_face_x, h_face_x); upload(d_face_y, h_face_y); upload(d_face_z, h_face_z);
    upload(d_wall_distance, h_first_height); upload(d_surface_z, h_surface_z);
    upload(d_normal_x, h_normal_x); upload(d_normal_y, h_normal_y); upload(d_nz, h_normal_z);
    fill(d_material,      nf, 0);
    fill(d_reflectance,   nf, m_ibebal_config.shortwave_refl);
    fill(d_emittance,     nf, m_ibebal_config.emit_factor);
    fill(d_conductivity,      nf, m_ibebal_config.conduct_coef);
    fill(d_heat_capacity,    nf, m_ibebal_config.vol_heat_cap);
    fill(d_layer_depth,    nf, m_ibebal_config.slab_depth);
    fill(d_skin_temp,   nf, m_ibebal_config.T_surface_init);
    fill(d_slab_temp,   nf * static_cast<size_t>(num_slab_layers()), m_ibebal_config.T_surface_init);
    {
        std::vector<Real> fs(nf), fg(nf), fb(nf, 0.0);
        for (size_t n = 0; n < nf; ++n) {
            const bool roof = (h_face_axis[n] == 2);
            fs[n] = roof ? 1.0 : 0.5;
            fg[n] = roof ? 0.0 : 0.5;
        }
        upload(d_sky_view, fs); upload(d_ground_view, fg); upload(d_building_view, fb);
    }
    fill(d_ground_lit,  nf, Real(0.0));
    fill(d_ground_ray_start,     nf + 1, 0);
    fill(d_ground_far_count,       nf, 0);
    d_ground_hit_list.clear();
    d_ground_ray_list.clear();
    d_rooftop_index.clear();
    m_rooftop_offsets.clear();
    m_rooftop_lists_built = false;
    m_hit_lists_built = false;
    fill(d_shade_fraction,        nf, Real(0.0));
    fill(d_solar_direct_in,  nf, Real(0.0));
    fill(d_solar_diffuse_in, nf, Real(0.0));
    fill(d_thermal_down_in,    nf, Real(0.0));
    fill(d_air_temp,         nf, m_ibebal_config.T_surface_init);
    fill(d_air_potential_temp,     nf, m_ibebal_config.T_surface_init);
    fill(d_air_density,           nf, Real(1.0));
    fill(d_tangent_wind,         nf, Real(0.0));
    fill(d_friction_speed,         nf, Real(0.0));
    fill(d_solar_absorbed,   nf, Real(0.0));
    fill(d_longwave_net,   nf, Real(0.0));
    fill(d_H,        nf, Real(0.0));
    fill(d_latent_flux,       nf, Real(0.0));
    fill(d_G,        nf, Real(0.0));
    fill(d_external_heat,    nf, m_ibebal_config.ext_flux_uniform);
    fill(d_sensible_coeff,  nf, Real(0.0));
    fill(d_conv_velocity,   nf, Real(0.0));
    fill(d_mo_len,     nf, Real(1.0e30));
    fill(d_inversion_z,      nf, Real(0.0));
    fill(d_thermal_ext,   nf, Real(0.0));
    fill(d_balance_error,    nf, Real(0.0));
    fill(d_iter_count,    nf, 0);
    Gpu::streamSynchronize();

    if (m_ibebal_config.debug) { emit_debug_summary(); }
}

void
ImmersedFaceSet::build_ray_lookup (const std::vector<const ImmersedFaceSet*>& below)
{
    const Box& domain = m_geom.Domain();
    Real z_max = m_column_ceiling;
    for (const ImmersedFaceSet* c : below) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(c->m_column_top_index.ok(), "sim.ibebal: a level below has not been built");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(c->m_geom.Domain().smallEnd(2) == domain.smallEnd(2),
                                         "sim.ibebal: the levels do not share the ground index");
        z_max = std::max(z_max, c->m_column_ceiling);
        m_surface_z = std::min(m_surface_z, c->m_surface_z);
    }
    m_column_ceiling = z_max;
    const Real view_min_sin = m_min_view_extent;
    const Real sun_min_sin  = std::sin(m_ibebal_config.solar_min_elev_deg * PI / 180.0);
    const Real min_sin_floor  = std::min(view_min_sin, sun_min_sin);
    const Real height  = z_max - m_surface_z;
    const int halo[2] = { ibebal::trace_halo_cells(height, m_grid_spacing[0], min_sin_floor), ibebal::trace_halo_cells(height, m_grid_spacing[1], min_sin_floor) };
    m_ray_step_limit = static_cast<int>(std::min(Long(std::numeric_limits<int>::max() / 2), Long(halo[0]) + Long(halo[1])));
    m_ray_reach[0] = halo[0];
    m_ray_reach[1] = halo[1];

    Box bbox;
    for (MFIter mfi(m_column_top_index); mfi.isValid(); ++mfi) {
        if (bbox.ok()) { bbox.minBox(mfi.validbox()); } else { bbox = mfi.validbox(); }
    }
    Box patch;
    m_is_wrapped_x = m_is_wrapped_y = false;
    bool spans = true;
    for (int d = 0; d < 2; ++d) { m_ray_margin[d] = std::min(halo[d], domain.length(d)); }
    m_ray_margin[2] = 0;
    if (bbox.ok()) {
        patch = bbox;
        for (int d = 0; d < 2; ++d) {
            patch.grow(d, m_ray_margin[d]);
            if (m_geom.isPeriodic(d)) {
                if (patch.length(d) >= domain.length(d)) {
                    patch.setRange(d, domain.smallEnd(d), domain.length(d));
                    (d == 0 ? m_is_wrapped_x : m_is_wrapped_y) = true;
                }
            } else {
                patch.setSmall(d, std::max(patch.smallEnd(d), domain.smallEnd(d)));
                patch.setBig(d, std::min(patch.bigEnd(d), domain.bigEnd(d)));
            }
            spans = spans && (patch.smallEnd(d) == domain.smallEnd(d) && patch.length(d) == domain.length(d));
        }
    }
    m_ray_region = patch;
    ParallelDescriptor::ReduceBoolAnd(spans);
    m_lookup_spans_domain = spans;

    std::vector<int> mine;
    if (patch.ok()) {
        mine = { patch.smallEnd(0), patch.smallEnd(1), patch.smallEnd(2),
                 patch.bigEnd(0), patch.bigEnd(1), patch.bigEnd(2), ParallelDescriptor::MyProc() };
    }
    const std::vector<int> all = replicate_to_ranks(mine);
    BoxList bl;
    Vector<int> pmap;
    for (size_t n = 0; n + 7 <= all.size(); n += 7) {
        bl.push_back(Box(IntVect(all[n], all[n + 1], all[n + 2]), IntVect(all[n + 3], all[n + 4], all[n + 5])));
        pmap.push_back(all[n + 6]);
    }
    m_ray_index_patch.clear();
    m_ground_patch.clear();
    m_ground_patch_built = false;
    m_ray_elevation_patch.clear();
    if (bl.isEmpty()) { return; }
    const BoxArray patch_layout(std::move(bl));
    const DistributionMapping patch_distmap(pmap);
    m_ray_index_patch.define(patch_layout, patch_distmap, 1, 0);
    m_ray_index_patch.setVal(-1);
    m_ray_elevation_patch.define(patch_layout, patch_distmap, 2, 0);
    m_ray_elevation_patch.setVal(m_surface_z);

    for (const ImmersedFaceSet* c : below) {
        const Box& cdom = c->m_geom.Domain();
        const IntVect ratio(AMREX_D_DECL(domain.length(0) / cdom.length(0), domain.length(1) / cdom.length(1), 1));
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ratio[0] * cdom.length(0) == domain.length(0) && ratio[1] * cdom.length(1) == domain.length(1),
                                         "sim.ibebal: the domains of the levels are not damping_retries of one another");
        iMultiFab crse(amrex::coarsen(patch_layout, ratio), patch_distmap, 1, 0);
        crse.setVal(-2);
        crse.ParallelCopy(c->m_column_top_index, 0, 0, 1, IntVect(0), IntVect(0), c->m_geom.periodicity());
        MultiFab coarse_height_map(amrex::coarsen(patch_layout, ratio), patch_distmap, 2, 0);
        constexpr Real missing = Real(-1.e30);
        coarse_height_map.setVal(missing);
        coarse_height_map.ParallelCopy(c->m_column_heights, 0, 0, 2, IntVect(0), IntVect(0), c->m_geom.periodicity());
        const int rx = ratio[0], ry = ratio[1];
        for (MFIter mfi(m_ray_index_patch); mfi.isValid(); ++mfi) {
            const Box& pb = mfi.validbox();
            auto const& p  = m_ray_index_patch.array(mfi);
            auto const& cr = crse.const_array(mfi);
            auto const& ph = m_ray_elevation_patch.array(mfi);
            auto const& ch = coarse_height_map.const_array(mfi);
            ParallelFor(pb, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int ic = amrex::coarsen(i, rx), jc = amrex::coarsen(j, ry);
                const int kc = cr(ic, jc, k);
                if (kc == -2) { return; }
                p(i, j, k) = kc;
                if (ch(ic, jc, k, 0) != missing) {
                    ph(i,j,k,0) = ch(ic,jc,k,0);
                    ph(i,j,k,1) = ch(ic,jc,k,1);
                }
            });
        }
    }
    m_ray_index_patch.ParallelCopy(m_column_top_index, 0, 0, 1, IntVect(0), IntVect(0), m_geom.periodicity());
    m_ray_elevation_patch.ParallelCopy(m_column_heights, 0, 0, 2, IntVect(0), IntVect(0), m_geom.periodicity());
    Gpu::streamSynchronize();

    if (m_ibebal_config.debug) {
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " ray map: halo " << m_ray_margin[0] << " x " << m_ray_margin[1]
                << " cells for rays " << std::asin(min_sin_floor) * 180.0 / PI << " deg above the horizon over "
                << height << " m (hemisphere " << std::asin(view_min_sin) * 180.0 / PI << " deg, sun floor "
                << m_ibebal_config.solar_min_elev_deg << " deg); " << (spans ? "every rank's patch spans the domain" : "the patches do not span the domain")
                << "; " << below.size() << " level(s) below merged\n";
        std::ostringstream os;
        os << "[IBSEB DEBUG] lev=" << m_lev << " rank " << ParallelDescriptor::MyProc() << ": ray map patch " << patch
           << (m_is_wrapped_x ? " wraps in x" : "") << (m_is_wrapped_y ? " wraps in y" : "")
           << ", " << (patch.ok() ? patch.numPts() * sizeof(int) / 1024.0 : 0.0) << " kB\n";
        AllPrint() << os.str();
    }
}

void
ImmersedFaceSet::warn_fixed_sun_below_ground () const
{
    if (m_ibebal_config.solar_mode != "fixed" || m_lookup_spans_domain) { return; }
    const Real sun_elevation_deg = 90.0 - m_ibebal_config.sun_zen_angle_deg;
    if (sun_elevation_deg >= m_ibebal_config.solar_min_elev_deg) { return; }
    std::ostringstream os;
    os << "sim.ibebal: the fixed sun stands " << sun_elevation_deg << " deg above the horizon, below sim.ibebal.solar_min_elev_deg = "
       << m_ibebal_config.solar_min_elev_deg << ", and the ray map of level " << m_lev << " does not span the domain: a building"
       " farther than " << m_ray_margin[0] * m_grid_spacing[0] << " m in x or " << m_ray_margin[1] * m_grid_spacing[1] << " m in y from a face casts no shadow"
       " on it, nor on the ground beneath the face's column (sim.ibebal.bldg_sweep). Lower sim.ibebal.solar_min_elev_deg to the sun's elevation for exact shadows.";
    if (ParallelDescriptor::IOProcessor()) { Warning(os.str().c_str()); }
}

ibebal::ShadowColumnMap
ImmersedFaceSet::ray_lookup () const
{
    ibebal::ShadowColumnMap m;
    if (m_ray_region.ok()) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_ray_index_patch.local_size() == 1, "sim.ibebal: the ray map holds no patch for this rank");
        m.top = m_ray_index_patch.const_array(m_ray_index_patch.IndexArray()[0]);
        m.heights = m_ray_elevation_patch.const_array(m_ray_elevation_patch.IndexArray()[0]);
    }
    m.ilo = m_domain_low[0]; m.jlo = m_domain_low[1];
    m.nx = m_cells_x; m.ny = m_cells_y;
    m.wrap_x_on = m_is_wrapped_x; m.wrap_y_on = m_is_wrapped_y;
    m.x_lo = m_x_origin; m.origin_y = m_y_origin;
    m.dx = m_grid_spacing[0]; m.dy = m_grid_spacing[1]; m.dz = m_grid_spacing[2];
    m.z_ground_mf = m_surface_z;
    m.z_max = m_column_ceiling;
    m.max_steps = m_ray_step_limit;
    m.half_window_x = m_ray_reach[0];
    m.search_span_y = m_ray_reach[1];
    return m;
}

void
ImmersedFaceSet::append_lower_level_occluders (const std::vector<const ImmersedFaceSet*>& below)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!below.empty(), "sim.ibebal: append_lower_level_occluders() needs the levels below");
    build_ray_lookup(below);
    warn_fixed_sun_below_ground();
}

void
ImmersedFaceSet::map_buildings_to_root (const ImmersedFaceSet& coarser, const IntVect& ratio)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(coarser.m_building_labels.ok(),
                                     "sim.ibebal: the level below released its labels before this level was mapped");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(coarser.m_geom.Domain().smallEnd(2) == m_geom.Domain().smallEnd(2),
                                     "sim.ibebal: the levels do not share the ground");
    const int klo = m_geom.Domain().smallEnd(2);
    const IntVect refine_ratio_xy(AMREX_D_DECL(ratio[0], ratio[1], 1));
    iMultiFab crse(amrex::coarsen(m_building_labels.boxArray(), refine_ratio_xy), m_building_labels.DistributionMap(), 1, 0);
    crse.setVal(0);
    crse.ParallelCopy(coarser.m_building_labels, 0, 0, 1, IntVect(0), IntVect(0), coarser.m_geom.periodicity());
    std::map<std::pair<int, int>, Long> votes;
    for (MFIter mfi(m_building_labels); mfi.isValid(); ++mfi) {
        const Box& vb = mfi.validbox();
        const HostIndexGrid lab(m_building_labels[mfi]);
        const HostIndexGrid cl(crse[mfi]);
        auto const& a = lab.array();
        auto const& c = cl.array();
        const auto lo = lbound(vb);
        const auto hi = ubound(vb);
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                const int b = a(i, j, klo);
                if (b == 0) { continue; }
                const int bc = c(amrex::coarsen(i, ratio[0]), amrex::coarsen(j, ratio[1]), klo);
                if (bc > 0 && coarser.m_to_root_building[bc] > 0) { ++votes[{b, coarser.m_to_root_building[bc]}]; }
            }
        }
    }
    std::vector<Long> mine;
    for (const auto& [key, n] : votes) { mine.push_back(key.first); mine.push_back(key.second); mine.push_back(n); }
    const std::vector<Long> all = replicate_to_ranks(mine);
    std::vector<std::map<int, Long>> tally(m_num_buildings + 1);
    for (size_t n = 0; n + 3 <= all.size(); n += 3) { tally[static_cast<int>(all[n])][static_cast<int>(all[n + 1])] += all[n + 2]; }
    std::vector<int> unmapped;
    for (int b = 1; b <= m_num_buildings; ++b) {
        int best = 0;
        Long best_count = 0;
        for (const auto& [id, n] : tally[b]) {
            if (n > best_count) { best = id; best_count = n; }
        }
        m_to_root_building[b] = best;
        if (best == 0) { unmapped.push_back(b); }
    }
    if (!unmapped.empty() && coarser.m_num_buildings > 0) {
        std::ostringstream os;
        os << "sim.ibebal: level " << m_lev << " has " << unmapped.size()
           << " building(s) that no labeled column of the level below lies under (level " << m_lev << " number";
        for (int b : unmapped) { os << " " << b; }
        os << "); they take sim.ibebal.material_fallback and root_building_index = 0 in the report";
        if (ParallelDescriptor::IOProcessor()) { Warning(os.str().c_str()); }
    }
    if (m_ibebal_config.debug) {
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " building_mask as level 0 numbers them:";
        for (int b = 1; b <= m_num_buildings; ++b) { Print() << " " << b << "->" << m_to_root_building[b]; }
        Print() << "\n";
    }
}

void
ImmersedFaceSet::estimate_sky_visibility ()
{
    const int az_count = m_ibebal_config.view_az_bins, el_count = m_ibebal_config.view_el_bins;
    const ibebal::ShadowColumnMap rm = ray_lookup();
    const int*  pd = d_face_dir.data();  const int* ps = d_face_side.data();
    const Real* pnx = d_normal_x.data(); const Real* pny = d_normal_y.data(); const Real* pnz = d_nz.data();
    const Real* pxf = d_face_x.data();  const Real* pyf = d_face_y.data();  const Real* pzf = d_face_z.data();
    Real* pfs = d_sky_view.data(); Real* pfg = d_ground_view.data(); Real* pfb = d_building_view.data();
    ParallelFor(m_num_faces, [=] AMREX_GPU_DEVICE (int f) noexcept {
        int sky_hits = 0, ground_hits = 0, bldg_hits = 0;
        for (int ie = 0; ie < el_count; ++ie) {
            for (int ia = 0; ia < az_count; ++ia) {
                Real sx, sy, sz;
                if (pd[f] == 2 && (pnx[f] != 0.0 || pny[f] != 0.0)) {
                    ibebal::hemisphere_sample_direction(pnx[f], pny[f], pnz[f], ia, ie, az_count, el_count, sx, sy, sz);
                } else {
                    ibebal::hemisphere_sample_direction(pd[f], -ps[f], ia, ie, az_count, el_count, sx, sy, sz);
                }
                const int hit = ibebal::trace_hit(pxf[f], pyf[f], pzf[f], sx, sy, sz, rm);
                if (hit == ibebal::HIT_SKY) ++sky_hits; else if (hit == ibebal::HIT_GROUND) ++ground_hits; else ++bldg_hits;
            }
        }
        const Real inv = ibebal::hemisphere_sample_weight(az_count, el_count);
        pfs[f] = sky_hits * inv; pfg[f] = ground_hits * inv; pfb[f] = bldg_hits * inv;
    });
    Gpu::streamSynchronize();
    if (m_ibebal_config.ground_sees_shadow || m_ibebal_config.ground_sees_sky) { build_ground_hit_lists(); }

    if (m_ibebal_config.debug) {
        std::vector<Real> fs(m_num_faces), fg(m_num_faces), fb(m_num_faces);
        Gpu::copy(Gpu::deviceToHost, d_sky_view.begin(), d_sky_view.end(), fs.begin());
        Gpu::copy(Gpu::deviceToHost, d_ground_view.begin(), d_ground_view.end(), fg.begin());
        Gpu::copy(Gpu::deviceToHost, d_building_view.begin(), d_building_view.end(), fb.begin());
        Gpu::streamSynchronize();
        Real s[3] = {0.0, 0.0, 0.0};
        for (int n = 0; n < m_num_faces; ++n) { s[0] += fs[n]; s[1] += fg[n]; s[2] += fb[n]; }
        ParallelDescriptor::ReduceRealSum(s, 3);
        const Real face_count_all = amrex::max(Real(1.0), static_cast<Real>(m_num_faces_dir[0] + m_num_faces_dir[1] + m_num_faces_dir[2]));
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " view fractions: " << az_count * el_count
                << " rays per face, mean f_sky=" << s[0] / face_count_all << " f_ground=" << s[1] / face_count_all
                << " bldg_frac=" << s[2] / face_count_all << "\n";
    }
}

void
ImmersedFaceSet::build_ground_hit_lists ()
{
    const int az_count = m_ibebal_config.view_az_bins, el_count = m_ibebal_config.view_el_bins;
    const int rays_per_face = az_count * el_count;
    const ibebal::ShadowColumnMap rm = ray_lookup();
    const int*  pd = d_face_dir.data();  const int* ps = d_face_side.data();
    const int*  pi = d_i.data();    const int* pj = d_j.data();
    const Real* pxf = d_face_x.data();  const Real* pyf = d_face_y.data();  const Real* pzf = d_face_z.data();
    std::vector<int> start(static_cast<size_t>(m_num_faces) + 1, 0), distant_hits(m_num_faces, 0), rays;
    std::vector<unsigned int> land;
    const int batch = amrex::max(1, (1 << 22) / rays_per_face);
    Gpu::DeviceVector<unsigned int> d_landing_codes;
    std::vector<unsigned int> word;
    Long kept_landings = 0;
    for (int f0 = 0; f0 < m_num_faces; f0 += batch) {
        const int nb = amrex::min(batch, m_num_faces - f0);
        d_landing_codes.resize(static_cast<size_t>(nb) * rays_per_face);
        unsigned int* pword = d_landing_codes.data();
        ParallelFor(nb, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = f0 + m;
            unsigned int* w = pword + static_cast<Long>(m) * rays_per_face;
            for (int ie = 0; ie < el_count; ++ie) {
                for (int ia = 0; ia < az_count; ++ia) {
                    Real sx, sy, sz;
                    ibebal::hemisphere_sample_direction(pd[f], -ps[f], ia, ie, az_count, el_count, sx, sy, sz);
                    w[ie * az_count + ia] = ibebal::trace_landing_word(pxf[f], pyf[f], pzf[f], sx, sy, sz, rm, pi[f], pj[f]);
                }
            }
        });
        Gpu::streamSynchronize();
        word.resize(d_landing_codes.size());
        Gpu::copy(Gpu::deviceToHost, d_landing_codes.begin(), d_landing_codes.end(), word.begin());
        Gpu::streamSynchronize();
        for (int m = 0; m < nb; ++m) {
            const int f = f0 + m;
            unsigned int* w = word.data() + static_cast<size_t>(m) * rays_per_face;
            std::sort(w, w + rays_per_face);
            for (int n = 0; n < rays_per_face; ++n) {
                if (w[n] == ibebal::landing_miss) { continue; }
                if (w[n] == ibebal::landing_outside_window) { ++distant_hits[f]; continue; }
                ++kept_landings;
                if (n > 0 && w[n] == w[n - 1]) { ++rays.back(); }
                else { land.push_back(w[n]); rays.push_back(1); }
            }
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(land.size() < static_cast<size_t>(std::numeric_limits<int>::max()),
                "sim.ibebal.ground_sees_shadow: more ground landings on one rank than an int counts;"
                " lower sim.ibebal.view_az_bins / view_el_bins or use more ranks");
            start[f + 1] = static_cast<int>(land.size());
        }
    }
    upload(d_ground_ray_start, start);
    upload(d_ground_far_count, distant_hits);
    upload(d_ground_hit_list, land);
    upload(d_ground_ray_list, rays);
    Gpu::streamSynchronize();
    m_hit_lists_built = true;

    if (m_ibebal_config.debug) {
        Long sums[3] = {static_cast<Long>(land.size()), kept_landings, 0};
        for (int n = 0; n < m_num_faces; ++n) { sums[2] += distant_hits[n]; }
        ParallelDescriptor::ReduceLongSum(sums, 3);
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " ground view shadow: " << sums[1] << " ground rays land in "
                << sums[0] << " columns kept (" << sums[0] * Long(sizeof(unsigned int) + sizeof(int)) << " bytes), "
                << sums[2] << " ground rays to the far field\n";
    }
}

void
ImmersedFaceSet::compute_thermal_exchange (const MultiFab& cons, const DualStreamCanopyView& canopy_params)
{
    if (m_ibebal_config.lw_method == "two_stream") {
        compute_thermal_two_stream(cons, canopy_params);
        return;
    }
    const Real  sigma  = ibebal::STEFAN_BOLTZ;
    const bool  gray   = (m_ibebal_config.lw_method == "gray");
    const Real  lw_fixed_value = m_ibebal_config.lw_fixed, sky_emiss = m_ibebal_config.sky_emit_factor;
    const Real  ground_emiss  = m_ibebal_config.ground_emit_factor;
    const Real* pemiss   = d_emittance.data();
    const Real  Tg4    = std::pow(m_ibebal_config.T_terrain, 4);
    const int*  pi = d_i.data();  const int* pj = d_j.data();  const int* pk = d_k.data();
    const Real* pfs = d_sky_view.data(); const Real* pfg = d_ground_view.data(); const Real* pfb = d_building_view.data();
    const Real* pT = d_skin_temp.data();
    Real* pTa = d_air_temp.data(); Real* pin = d_thermal_down_in.data(); Real* plw_net = d_longwave_net.data();
    Real* pext = d_thermal_ext.data();
    const int vap_comp_index = m_vapor_comp;
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const int f0 = m_fab_face_offsets[mfi.LocalIndex()];
        const int f1 = m_fab_face_offsets[mfi.LocalIndex() + 1];
        auto const& c = cons.const_array(mfi);
        ParallelFor(f1 - f0, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = f0 + m;
            const Real rho = c(pi[f], pj[f], pk[f], ConsDensity_comp);
            const Real qv  = cell_specific_humidity(c, pi[f], pj[f], pk[f], vap_comp_index);
            const Real Ta  = getTempFromRhoRhoTheta(rho, c(pi[f], pj[f], pk[f], RhoPotTemp_comp), qv);
            const Real lw_sky_flux = gray ? sky_emiss * sigma * Ta * Ta * Ta * Ta : lw_fixed_value;
            const Real Ts4 = pT[f] * pT[f] * pT[f] * pT[f];
            const Real lw_incident = pfs[f] * lw_sky_flux + pfg[f] * ground_emiss * sigma * Tg4;
            const Real lw_total_in  = lw_incident + pfb[f] * sigma * Ts4;
            pTa[f]  = Ta;
            pext[f] = lw_incident;
            pin[f]  = lw_total_in;
            plw_net[f] = pemiss[f] * (lw_total_in - sigma * Ts4);
        });
    }
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::compute_thermal_two_stream (const MultiFab& cons, const DualStreamCanopyView& canopy_params)
{
    const Real  sigma = ibebal::STEFAN_BOLTZ;
    const bool  have  = canopy_params.valid();
    const int   k0    = m_domain_low[2];
    const Real* pemiss  = d_emittance.data();
    const int*  pi = d_i.data();  const int* pj = d_j.data();  const int* pk = d_k.data();
    const int*  pd = d_face_dir.data();  const int* ps = d_face_side.data();
    const Real* pfs = d_sky_view.data(); const Real* pfg = d_ground_view.data(); const Real* pfb = d_building_view.data();
    const Real* pT = d_skin_temp.data();
    Real* pTa = d_air_temp.data(); Real* pin = d_thermal_down_in.data(); Real* plw_net = d_longwave_net.data();
    Real* pext = d_thermal_ext.data();
    const int vap_comp_index = m_vapor_comp;
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const int f0 = m_fab_face_offsets[mfi.LocalIndex()];
        const int f1 = m_fab_face_offsets[mfi.LocalIndex() + 1];
        auto const& c = cons.const_array(mfi);
        const auto beam = have ? canopy_params.beam->const_array(mfi) : Array4<const Real>{};
        const auto cosz = have ? canopy_params.sun_incidence_cos->const_array(mfi) : Array4<const Real>{};
        const auto flux = have ? canopy_params.fluxes->const_array(mfi) : Array4<const Real>{};
        ParallelFor(f1 - f0, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = f0 + m;
            const Real rho = c(pi[f], pj[f], pk[f], ConsDensity_comp);
            pTa[f] = getTempFromRhoRhoTheta(rho, c(pi[f], pj[f], pk[f], RhoPotTemp_comp),
                                      cell_specific_humidity(c, pi[f], pj[f], pk[f], vap_comp_index));
            if (!have) {
                pext[f] = 0.0; pin[f] = 0.0; plw_net[f] = 0.0;
                return;
            }
            const Real Ts4 = pT[f] * pT[f] * pT[f] * pT[f];
            const DualStreamFaceSky sky = dual_stream_face_sky(pi[f], pj[f], pk[f], k0, pd[f], ps[f], beam, cosz, flux);
            const Real lw_incident = pfs[f] * sky.lw_fixed + pfg[f] * sky.longwave_up;
            const Real lw_total_in  = lw_incident + pfb[f] * sigma * Ts4;
            pext[f] = lw_incident;
            pin[f]  = lw_total_in;
            plw_net[f] = pemiss[f] * (lw_total_in - sigma * Ts4);
        });
    }
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::verify_canopy_grid (const MultiFab& cons, const DualStreamCanopyView& canopy_params) const
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(canopy_params.valid(),
        "sim.ibebal.radiativetransfer = two_stream: level " + std::to_string(m_lev) + "'s two-stream view is incomplete");
    const BoxArray& ba = cons.boxArray();
    const DistributionMapping& dm = cons.DistributionMap();
    const auto& beam = *canopy_params.beam;
    const auto& cosz = *canopy_params.sun_incidence_cos;
    const auto& flux = *canopy_params.fluxes;
    bool ok = flux.boxArray() == ba && flux.DistributionMap() == dm && flux.nComp() >= 4 && flux.nGrowVect()[2] >= 1 &&
              beam.boxArray().size() == ba.size() && beam.DistributionMap() == dm &&
              cosz.boxArray().size() == ba.size() && cosz.DistributionMap() == dm;
    for (int n = 0; ok && n < static_cast<int>(ba.size()); ++n) {
        const Box& b = beam.boxArray()[n];
        const Box& c = cosz.boxArray()[n];
        for (int d = 0; d < 2; ++d) {
            ok = ok && b.smallEnd(d) == ba[n].smallEnd(d) && b.bigEnd(d) == ba[n].bigEnd(d) &&
                       c.smallEnd(d) == ba[n].smallEnd(d) && c.bigEnd(d) == ba[n].bigEnd(d);
        }
        ok = ok && b.smallEnd(2) == 0 && b.bigEnd(2) >= top_iface_index() && c.smallEnd(2) == 0;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok,
        "sim.ibebal.radiativetransfer = two_stream: level " + std::to_string(m_lev) +
        "'s two-stream beam, cosine of the zenith_angle or interface fluxes are not laid out on the level's grids");
    if (m_ibebal_config.ground_sees_shadow) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(canopy_params.ground_beam_albedo != nullptr,
            "sim.ibebal.ground_sees_shadow with sim.ibebal.radiativetransfer = two_stream: level " + std::to_string(m_lev) +
            "'s two-stream view holds no direct-beam shortwave_refl of the ground");
        const auto& alb = *canopy_params.ground_beam_albedo;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(alb.nComp() >= 2,
            "sim.ibebal.ground_sees_shadow with sim.ibebal.radiativetransfer = two_stream: level " + std::to_string(m_lev) +
            "'s field of the columns' direct-beam shortwave_refl holds no second component (the interface each column starts on)");
        bool albedo_layout_ok = alb.boxArray().size() == ba.size() && alb.DistributionMap() == dm;
        for (int n = 0; albedo_layout_ok && n < static_cast<int>(ba.size()); ++n) {
            const Box& a = alb.boxArray()[n];
            for (int d = 0; d < 2; ++d) {
                albedo_layout_ok = albedo_layout_ok && a.smallEnd(d) == ba[n].smallEnd(d) && a.bigEnd(d) == ba[n].bigEnd(d);
            }
            albedo_layout_ok = albedo_layout_ok && a.smallEnd(2) == 0;
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(albedo_layout_ok,
            "sim.ibebal.ground_sees_shadow with sim.ibebal.radiativetransfer = two_stream: level " + std::to_string(m_lev) +
            "'s direct-beam shortwave_refl of the ground is not laid out on the level's columns");
    }
}

void
ImmersedFaceSet::assign_surface_types ()
{
    if (m_ibebal_config.material_path.empty()) { return; }
    const Vector<IbEbalMaterial> table = read_ibebal_materials(m_ibebal_config.material_path);
    auto find = [&](int id) -> const IbEbalMaterial& {
        for (const auto& m : table) { if (m.material_key == id) return m; }
        Abort("sim.ibebal: material id " + std::to_string(id) + " is not in " + m_ibebal_config.material_path);
        return table[0];
    };
    std::vector<int> h_b(m_num_faces);
    Gpu::copy(Gpu::deviceToHost, d_building_id.begin(), d_building_id.end(), h_b.begin());
    Gpu::streamSynchronize();
    std::vector<int>  h_material_id(m_num_faces);
    std::vector<Real> h_albedo(m_num_faces), h_emiss(m_num_faces), h_k(m_num_faces), h_rho_cp(m_num_faces), h_thick(m_num_faces);
    for (int n = 0; n < m_num_faces; ++n) {
        const int b = m_to_root_building[h_b[n]];
        int id = m_ibebal_config.material_fallback;
        if (b >= 1 && b <= static_cast<int>(m_ibebal_config.material_per_building.size())) {
            id = m_ibebal_config.material_per_building[b - 1];
        }
        const IbEbalMaterial& m = find(id);
        h_material_id[n] = m.material_key; h_albedo[n] = m.shortwave_refl; h_emiss[n] = m.emit_factor;
        h_k[n] = m.conduct_coef; h_rho_cp[n] = m.vol_heat_cap; h_thick[n] = m.slab_depth;
    }
    upload(d_material, h_material_id); upload(d_reflectance, h_albedo); upload(d_emittance, h_emiss);
    upload(d_conductivity, h_k); upload(d_heat_capacity, h_rho_cp); upload(d_layer_depth, h_thick);
    Gpu::streamSynchronize();
    if (m_ibebal_config.debug) {
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " materials: " << table.size() << " in "
                << m_ibebal_config.material_path << ", default id " << m_ibebal_config.material_fallback;
        for (size_t b = 0; b < m_ibebal_config.material_per_building.size(); ++b) {
            Print() << ", building " << b + 1 << " -> " << m_ibebal_config.material_per_building[b];
        }
        Print() << "\n";
        for (const auto& m : table) {
            Print() << "[IBSEB DEBUG]   material " << m.material_key << " (" << m.name << "): shortwave_refl=" << m.shortwave_refl
                    << " emit_factor=" << m.emit_factor << " k=" << m.conduct_coef << " W/m/K vol_heat_cap=" << m.vol_heat_cap
                    << " J/m3/K slab_depth=" << m.slab_depth << " m\n";
        }
    }
}

void
ImmersedFaceSet::step_ground_conduction (Real dt)
{
    const int  nl   = num_slab_layers();
    const Real interior_temp = m_ibebal_config.T_room;
    const Real* pT  = d_skin_temp.data();
    const Real* pkt = d_conductivity.data(); const Real* prc = d_heat_capacity.data(); const Real* pth = d_layer_depth.data();
    Real* pS = d_slab_temp.data();   Real* pG = d_G.data();
    ParallelFor(m_num_faces, [=] AMREX_GPU_DEVICE (int f) noexcept {
        Real T[ibebal::SLAB_LAYER_CAP] = {};
        for (int l = 0; l < nl; ++l) { T[l] = pS[f * nl + l]; }
        const Real dz = pth[f] / nl;
        pG[f] = ibebal::advance_slab_fixed_surface(T, pT[f], interior_temp, pkt[f], prc[f], dz, dt, nl);
        for (int l = 0; l < nl; ++l) { pS[f * nl + l] = T[l]; }
    });
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::resolve_energy_budget (Real dt)
{
    const int  nl   = num_slab_layers();
    const Real interior_temp = m_ibebal_config.T_room;
    const Real skin_temp_floor = m_ibebal_config.skin_solve.T_lower, skin_temp_ceil = m_ibebal_config.skin_solve.T_upper;
    const Real tol  = m_ibebal_config.skin_solve.tol_K, max_step = m_ibebal_config.skin_solve.max_step_K;
    const int  max_iter = m_ibebal_config.skin_solve.max_iter;
    const Real* pkt = d_conductivity.data(); const Real* prc = d_heat_capacity.data(); const Real* pth = d_layer_depth.data();
    const Real* pemiss = d_emittance.data(); const Real* pfb = d_building_view.data();
    const Real* psw = d_solar_absorbed.data(); const Real* pq = d_external_heat.data(); const Real* pext = d_thermal_ext.data();
    const Real* pHc = d_sensible_coeff.data(); const Real* pTa = d_air_temp.data(); const Real* ptheta_air = d_air_potential_temp.data();
    const Real* pLE = d_latent_flux.data();
    Real* pT = d_skin_temp.data(); Real* pS = d_slab_temp.data(); Real* pG = d_G.data();
    Real* pH = d_H.data(); Real* pin = d_thermal_down_in.data(); Real* plw_net = d_longwave_net.data();
    Real* pres = d_balance_error.data(); int* pnewton_iters = d_iter_count.data();
    ParallelFor(m_num_faces, [=] AMREX_GPU_DEVICE (int f) noexcept {
        Real T[ibebal::SLAB_LAYER_CAP] = {};
        for (int l = 0; l < nl; ++l) { T[l] = pS[f * nl + l]; }
        const Real dz = pth[f] / nl;
        Real a = 0.0, b = 0.0;
        ibebal::slab_surface_response(T, interior_temp, pkt[f], prc[f], dz, dt, nl, a, b);
        const Real pressure_ratio_pow = pTa[f] / ptheta_air[f];
        const Real absorbed_ext_flux = pemiss[f] * pq[f];
        int newton_iters = 0; Real res = 0.0;
        const Real Ts = ibebal::solve_surface_balance(pT[f], psw[f], absorbed_ext_flux, pext[f], pemiss[f], pfb[f],
                                                  pHc[f], pressure_ratio_pow, ptheta_air[f], pLE[f], a, b,
                                                  skin_temp_floor, skin_temp_ceil, max_step, tol, max_iter, newton_iters, res);
        pG[f] = ibebal::advance_slab_fixed_surface(T, Ts, interior_temp, pkt[f], prc[f], dz, dt, nl);
        for (int l = 0; l < nl; ++l) { pS[f * nl + l] = T[l]; }
        const Real Ts4 = Ts * Ts * Ts * Ts;
        pin[f]  = pext[f] + pfb[f] * ibebal::STEFAN_BOLTZ * Ts4;
        plw_net[f] = pemiss[f] * (pin[f] - ibebal::STEFAN_BOLTZ * Ts4);
        pH[f]   = pHc[f] * (Ts / pressure_ratio_pow - ptheta_air[f]);
        pT[f]   = Ts;
        pres[f] = std::abs(psw[f] + absorbed_ext_flux + plw_net[f] - pH[f] - pLE[f] - pG[f]);
        pnewton_iters[f] = newton_iters;
    });
    Gpu::streamSynchronize();

    if (m_ibebal_config.debug) {
        std::vector<Real> h_r(m_num_faces), h_T(m_num_faces);
        std::vector<int>  h_n(m_num_faces);
        Gpu::copy(Gpu::deviceToHost, d_balance_error.begin(), d_balance_error.end(), h_r.begin());
        Gpu::copy(Gpu::deviceToHost, d_skin_temp.begin(), d_skin_temp.end(), h_T.begin());
        Gpu::copy(Gpu::deviceToHost, d_iter_count.begin(), d_iter_count.end(), h_n.begin());
        Gpu::streamSynchronize();
        Real rmax = 0.0; int nmax = 0; Long n_at_bound = 0;
        for (int n = 0; n < m_num_faces; ++n) {
            rmax = std::max(rmax, h_r[n]); nmax = std::max(nmax, h_n[n]);
            if (h_T[n] <= skin_temp_floor || h_T[n] >= skin_temp_ceil) { ++n_at_bound; }
        }
        ParallelDescriptor::ReduceRealMax(rmax);
        ParallelDescriptor::ReduceIntMax(nmax);
        ParallelDescriptor::ReduceLongSum(n_at_bound);
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " balance: dt=" << dt << " s newton iterations max=" << nmax
                << " residual max=" << rmax << " W/m2 faces at a bound=" << n_at_bound << "\n";
    }
}

void
ImmersedFaceSet::compute_turbulent_heat_flux (const MultiFab& cons, const MultiFab& xvel,
                             const MultiFab& yvel, const MultiFab& zvel, Real c_p,
                             const MultiFab* mo_len_ground, const MultiFab* mixing_depth_ground, Real bulk_mixing_depth)
{
    const Real z0   = m_ibebal_config.rough_wall, z0h = m_ibebal_config.rough_wall_heat;
    const bool stab_active = m_ibebal_config.stab_corr_on;
    const bool rib_stab_scheme = stab_active && (m_ibebal_config.stab_method == "rib_stab_scheme");
    const bool use_convective_scale = (m_ibebal_config.w_star_mode == "subgridtke");
    const bool seed = stab_active && !rib_stab_scheme && (mo_len_ground != nullptr) && (m_ibebal_config.mo_seed_mode == "ground");
    const bool use_pbl_height = use_convective_scale && (mixing_depth_ground != nullptr) && (m_ibebal_config.mix_depth_mode == "bl_height");
    const Real beta = m_ibebal_config.w_star_scale;
    const Real relax = m_ibebal_config.mo_relax;
    const Real zi_default = (bulk_mixing_depth > 0.0) ? bulk_mixing_depth : m_ibebal_config.z_i;
    const int*  pi = d_i.data();  const int* pj = d_j.data();  const int* pk = d_k.data();
    const int*  pd = d_face_dir.data();
    const Real* pT = d_skin_temp.data(); const Real* phb = d_mixing_depth.data(); const Real* pzf = d_face_z.data();
    const Real* pfirst_height = d_wall_distance.data(); const Real* psurface_z = d_surface_z.data();
    const Real* pnx = d_normal_x.data(); const Real* pny = d_normal_y.data(); const Real* pnz = d_nz.data();
    Real* pth = d_air_potential_temp.data(); Real* pair_density = d_air_density.data(); Real* pU = d_tangent_wind.data();
    Real* pus = d_friction_speed.data();     Real* pH = d_H.data();     Real* pTa = d_air_temp.data();
    Real* pHc = d_sensible_coeff.data();   Real* pws = d_conv_velocity.data(); Real* pol = d_mo_len.data(); Real* pzi = d_inversion_z.data();
    const int vap_comp_index = m_vapor_comp;
    for (MFIter mfi(cons); mfi.isValid(); ++mfi) {
        const int f0 = m_fab_face_offsets[mfi.LocalIndex()];
        const int f1 = m_fab_face_offsets[mfi.LocalIndex() + 1];
        auto const& c = cons.const_array(mfi);
        auto const& u = xvel.const_array(mfi);
        auto const& v = yvel.const_array(mfi);
        auto const& w = zvel.const_array(mfi);
        Array4<const Real> ol = seed     ? mo_len_ground->const_array(mfi) : Array4<const Real>{};
        Array4<const Real> pb = use_pbl_height ? mixing_depth_ground->const_array(mfi) : Array4<const Real>{};
        ParallelFor(f1 - f0, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = f0 + m;
            const int i = pi[f], j = pj[f], k = pk[f], d = pd[f];
            const Real rho = c(i, j, k, ConsDensity_comp);
            const Real rth = c(i, j, k, RhoPotTemp_comp);
            const Real th  = rth / rho;
            const Real Ta  = getTempFromRhoRhoTheta(rho, rth, cell_specific_humidity(c, i, j, k, vap_comp_index));
            const Real skin_pot_temp = pT[f] * th / Ta;
            Real U[3] = { Real(0.5) * (u(i, j, k) + u(i + 1, j, k)),
                          Real(0.5) * (v(i, j, k) + v(i, j + 1, k)),
                          Real(0.5) * (w(i, j, k) + w(i, j, k + 1)) };
            const Real Un = U[0]*pnx[f] + U[1]*pny[f] + U[2]*pnz[f];
            U[0] -= Un*pnx[f]; U[1] -= Un*pny[f]; U[2] -= Un*pnz[f];
            const Real Ut = amrex::max(std::sqrt(U[0] * U[0] + U[1] * U[1] + U[2] * U[2]), Real(1.0e-3));
            Real conv_vel = 0.0, depth = 0.0;
            if (use_convective_scale && pH[f] > 0.0) {
                if (d == 2) {
                    Real zi = use_pbl_height ? pb(i, j, 0) : zi_default;
                    if (!(zi > 0.0 && zi < 1.0e5)) { zi = zi_default; }
                    depth = amrex::max(zi - (pzf[f] - psurface_z[f]), phb[f]);
                } else {
                    depth = phb[f];
                }
                conv_vel = std::cbrt(GRAVITY_ACCEL / th * pH[f] / (rho * c_p) * depth);
            }
            const Real effective_wind_speed = std::sqrt(Ut * Ut + beta * beta * conv_vel * conv_vel);
            const Real delta = pfirst_height[f];
            const Real lnm = std::log(delta / z0), lnh = std::log(delta / z0h);
            Real ustar = VON_KARMAN * effective_wind_speed / lnm;
            Real th_fric_scale = VON_KARMAN * (th - skin_pot_temp) / lnh;
            Real log_heat_eff = lnh;
            Real mo_len = 1.0e30;
            if (rib_stab_scheme && d == 2) {
                const Real Rib = GRAVITY_ACCEL / th * delta * (th - skin_pot_temp) / (effective_wind_speed * effective_wind_speed);
                Real Fm = 1.0, Fh = 1.0;
                ibebal::bulk_stability_factors(Rib, delta / z0, VON_KARMAN * VON_KARMAN / (lnm * lnm), Fm, Fh);
                ustar   = VON_KARMAN * effective_wind_speed * std::sqrt(Fm) / lnm;
                log_heat_eff = amrex::max(lnh * std::sqrt(Fm) / Fh, Real(0.1));
                th_fric_scale  = VON_KARMAN * (th - skin_pot_temp) / log_heat_eff;
                mo_len    = ustar * ustar * th / (VON_KARMAN * GRAVITY_ACCEL * th_fric_scale + 1.0e-20);
            } else if (stab_active && d == 2) {
                stability_funcs sf;
                Real L = 1.0e30;
                if (seed) {
                    const Real Lg = ol(i, j, 0);
                    if (std::abs(Lg) > 0.0 && std::abs(Lg) < 1.0e5) { L = Lg; }
                }
                if (!(std::abs(L) < 1.0e5)) {
                    L = ustar * ustar * th / (VON_KARMAN * GRAVITY_ACCEL * th_fric_scale + 1.0e-20);
                }
                Real ustar_iter = ustar;
                for (int it = 0; it < 50; ++it) {
                    const Real zeta = delta / L;
                    const Real mom_psi = sf.calc_mom_psi(zeta), heat_psi = sf.calc_heat_psi(zeta);
                    const Real ustar_next = VON_KARMAN * effective_wind_speed / amrex::max(lnm - mom_psi, Real(0.1));
                    ustar_iter   = (it == 0) ? ustar_next : (1.0 - relax) * ustar_iter + relax * ustar_next;
                    log_heat_eff = amrex::max(lnh - heat_psi, Real(0.1));
                    th_fric_scale  = VON_KARMAN * (th - skin_pot_temp) / log_heat_eff;
                    const Real mo_len_new = ustar_iter * ustar_iter * th / (VON_KARMAN * GRAVITY_ACCEL * th_fric_scale + 1.0e-20);
                    const bool done = std::abs(mo_len_new - L) <= 1.0e-6 * std::abs(mo_len_new) &&
                                      std::abs(ustar_next - ustar_iter) <= 1.0e-6 * ustar_next;
                    L = mo_len_new;
                    if (done) { ustar_iter = ustar_next; break; }
                }
                ustar = ustar_iter;
                mo_len  = L;
            }
            pth[f]  = th;
            pTa[f]  = Ta;
            pair_density[f] = rho;
            pU[f]   = Ut;
            pus[f]  = ustar;
            pws[f]  = conv_vel;
            pol[f]  = mo_len;
            pzi[f]  = depth;
            pHc[f]  = rho * c_p * VON_KARMAN * ustar / log_heat_eff;
            pH[f]   = -rho * c_p * ustar * th_fric_scale;
        });
    }
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::add_surface_heat_source (MultiFab& source, const MultiFab& cons,
                                    const Geometry& geom, Real c_p, Real rdOverCp,
                                    const MultiFab* detJ) const
{
    const auto dx = geom.CellSizeArray();
    const Real vol = dx[0] * dx[1] * dx[2];
    const int*  pi = d_i.data();  const int* pj = d_j.data();  const int* pk = d_k.data();
    const Real* pH = d_H.data();  const Real* pA = d_face_area.data();
    const int vap_comp_index = m_vapor_comp;
    for (MFIter mfi(source); mfi.isValid(); ++mfi) {
        const int f0 = m_fab_face_offsets[mfi.LocalIndex()];
        const int f1 = m_fab_face_offsets[mfi.LocalIndex() + 1];
        auto const& src = source.array(mfi);
        auto const& c   = cons.const_array(mfi);
        const auto jac = detJ ? detJ->const_array(mfi) : Array4<const Real>{};
        ParallelFor(f1 - f0, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = f0 + m;
            const int i = pi[f], j = pj[f], k = pk[f];
            const Real pressure_ratio_pow = getExnerFromRhoTheta(c(i, j, k, RhoPotTemp_comp), rdOverCp, cell_specific_humidity(c, i, j, k, vap_comp_index));
            const Real zone_volume = vol * (jac ? jac(i,j,k) : Real(1.0));
            const Real tend  = pH[f] * pA[f] / (c_p * zone_volume * pressure_ratio_pow);
            Gpu::Atomic::AddNoRet(&src(i, j, k, RhoPotTemp_comp), tend);
        });
    }
    Gpu::streamSynchronize();
}

ImmersedFaceSet::SunSample
ImmersedFaceSet::sun_sample_at (Real time) const
{
    SunSample s;
    if (m_ibebal_config.solar_mode == "fixed") {
        s.zenith_angle  = m_ibebal_config.sun_zen_angle_deg  * PI / 180.0;
        s.sun_bearing = m_ibebal_config.solar_azimuth_deg * PI / 180.0;
        const Real cz = std::cos(s.zenith_angle);
        s.dni       = (cz > 0.0) ? m_ibebal_config.beam_normal : 0.0;
        s.diffuse_horizontal = (cz > 0.0) ? m_ibebal_config.diffuse_horiz : 0.0;
    } else if (m_ibebal_config.solar_mode == "two_stream") {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_two_stream_sun.set,
            "sim.ibebal.solar_mode = two_stream: the two-stream sun was not given before the sw_flux or the roof_field' shadow");
        const Real decl = m_two_stream_sun.decl;
        const Real ha   = m_two_stream_sun.sun_hour_angle;
        s.zenith_angle  = ibebal::sun_angle_from_vertical(m_two_stream_sun.north_deg, decl, ha);
        s.sun_bearing = ibebal::sun_bearing_angle(m_two_stream_sun.north_deg, decl, ha, s.zenith_angle);
        const Real cz = std::cos(s.zenith_angle);
        s.dni       = ibebal::clear_sky_direct_normal(cz, m_two_stream_sun.S0, m_ibebal_config.atmos_transmit, Real(1.0));
        s.diffuse_horizontal = ibebal::clear_sky_horizontal_diffuse(cz, m_two_stream_sun.S0, m_ibebal_config.atmos_transmit,
                                                 Real(1.0), m_ibebal_config.diffuse_coef);
    } else {
        const Real t_utc_clock = m_ibebal_config.utc_start_s + time;
        const Real day   = ibebal::calendar_day_at(m_ibebal_config.start_year_day, t_utc_clock);
        const Real decl  = ibebal::calc_solar_decl(day);
        const Real ha    = ibebal::calc_hour_angle(t_utc_clock, m_ibebal_config.site_east_deg, day);
        s.zenith_angle  = ibebal::sun_angle_from_vertical(m_ibebal_config.site_latitude_deg, decl, ha);
        s.sun_bearing = ibebal::sun_bearing_angle(m_ibebal_config.site_latitude_deg, decl, ha, s.zenith_angle);
        const Real cz = std::cos(s.zenith_angle);
        const Real e0 = ibebal::earth_sun_irradiance_scale(day);
        s.dni       = ibebal::clear_sky_direct_normal(cz, m_ibebal_config.solar_const_flux, m_ibebal_config.atmos_transmit, e0);
        s.diffuse_horizontal = ibebal::clear_sky_horizontal_diffuse(cz, m_ibebal_config.solar_const_flux, m_ibebal_config.atmos_transmit,
                                                 e0, m_ibebal_config.diffuse_coef);
    }
    ibebal::sun_unit_vector(s.zenith_angle, s.sun_bearing, s.sx, s.sy, s.sz);
    return s;
}

void
ImmersedFaceSet::compute_solar_radiation (Real time, const DualStreamCanopyView& canopy_params,
                              const MultiFab* geo_latitude, const MultiFab* geo_longitude)
{
    SunSample s = sun_sample_at(time);
    if (m_ibebal_config.solar_mode == "two_stream") { m_two_stream_sun.set = false; }
    m_current_sun = s;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_ibebal_config.ground_sees_shadow || m_hit_lists_built,
        "sim.ibebal.ground_sees_shadow: the sw_flux needs the faces' ground landings; call"
        " ImmersedFaceSet::estimate_sky_visibility() first");

    if (m_ibebal_config.radiativetransfer == "two_stream") {
        compute_solar_two_stream(canopy_params, geo_latitude, geo_longitude);
        return;
    }

    const Real sx = s.sx, sy = s.sy, sz = s.sz;
    const Real dni = s.dni, horiz_diffuse = s.diffuse_horizontal;
    const Real horiz_direct = dni * amrex::max(Real(0.0), sz);
    const Real ground_reflect_val = m_ibebal_config.ground_reflectance;
    const Real* palbedo = d_reflectance.data();
    const ibebal::ShadowColumnMap rm = ray_lookup();
    const Real* pnx = d_normal_x.data(); const Real* pny = d_normal_y.data(); const Real* pnz = d_nz.data();
    const Real* pxf = d_face_x.data();   const Real* pyf = d_face_y.data();  const Real* pzf = d_face_z.data();
    const Real* pfs = d_sky_view.data(); const Real* pfg = d_ground_view.data();
    Real* psh = d_shade_fraction.data();  Real* pdir = d_solar_direct_in.data();
    Real* psw_diffuse = d_solar_diffuse_in.data();  Real* psw_absorbed = d_solar_absorbed.data();
    const bool ground_shadow_on = m_ibebal_config.ground_sees_shadow;
    const Real hemi_weight = ibebal::hemisphere_sample_weight(m_ibebal_config.view_az_bins, m_ibebal_config.view_el_bins);
    const int* pi = d_i.data();  const int* pj = d_j.data();
    const int* pgs = d_ground_ray_start.data();  const int* pgf = d_ground_far_count.data();
    const unsigned int* pgl = d_ground_hit_list.data();  const int* pgr = d_ground_ray_list.data();
    Real* pground_lit_frac = d_ground_lit.data();
    ParallelFor(m_num_faces, [=] AMREX_GPU_DEVICE (int f) noexcept {
        const Real cos_incidence = pnx[f] * sx + pny[f] * sy + pnz[f] * sz;
        Real shadow = 0.0, direct = 0.0;
        if (sz > 0.0 && cos_incidence > 0.0 && dni > 0.0) {
            shadow = ibebal::trace_shadowed(pxf[f], pyf[f], pzf[f], sx, sy, sz, rm) ? 1.0 : 0.0;
            direct = dni * cos_incidence * (1.0 - shadow);
        }
        Real face_diffuse_flux;
        if (ground_shadow_on) {
            const Real fgl = (horiz_direct > 0.0)
                           ? ibebal::sun_visible_fraction(pi[f], pj[f], pgf[f], pgl + pgs[f], pgr + pgs[f],
                                                    pgs[f + 1] - pgs[f], hemi_weight, sx, sy, sz, rm)
                           : Real(0.0);
            pground_lit_frac[f] = fgl;
            face_diffuse_flux = pfs[f] * horiz_diffuse + pfg[f] * ground_reflect_val * (horiz_direct + horiz_diffuse) - (pfg[f] - fgl) * ground_reflect_val * horiz_direct;
        } else {
            face_diffuse_flux = pfs[f] * horiz_diffuse + pfg[f] * ground_reflect_val * (horiz_direct + horiz_diffuse);
        }
        psh[f]  = shadow;
        pdir[f] = direct;
        psw_diffuse[f] = face_diffuse_flux;
        psw_absorbed[f] = (1.0 - palbedo[f]) * (direct + face_diffuse_flux);
    });
    Gpu::streamSynchronize();

    if (m_ibebal_config.debug) {
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " sun: zenith_angle=" << s.zenith_angle * 180.0 / PI
                << " deg sun_bearing=" << s.sun_bearing * 180.0 / PI << " deg s=(" << s.sx << "," << s.sy << "," << s.sz
                << ") DNI=" << s.dni << " W/m2 diffuse_horizontal=" << s.diffuse_horizontal << " W/m2\n";
    }
}

void
ImmersedFaceSet::compute_solar_two_stream (const DualStreamCanopyView& canopy_params,
                                        const MultiFab* geo_latitude, const MultiFab* geo_longitude)
{
    const Real sx = m_current_sun.sx, sy = m_current_sun.sy, sz = m_current_sun.sz;
    const bool use_cell_sun = m_ibebal_config.solar_mode == "two_stream" && geo_latitude && geo_longitude;
    const Real decl = m_two_stream_sun.decl;
    const Real base_hour_angle = ibebal::day_fraction_hour_angle(m_two_stream_sun.frac_day, Real(0.0));
    const Real* palbedo = d_reflectance.data();
    const ibebal::ShadowColumnMap rm = ray_lookup();
    const int*  pi = d_i.data();  const int* pj = d_j.data();  const int* pk = d_k.data();
    const int   k0 = m_domain_low[2];
    const int*  pd  = d_face_dir.data();  const int* ps = d_face_side.data();
    const Real* pnx = d_normal_x.data(); const Real* pny = d_normal_y.data(); const Real* pnz = d_nz.data();
    const Real* pxf = d_face_x.data();   const Real* pyf = d_face_y.data();  const Real* pzf = d_face_z.data();
    const Real* pfs = d_sky_view.data(); const Real* pfg = d_ground_view.data();
    Real* psh = d_shade_fraction.data();  Real* pdir = d_solar_direct_in.data();
    Real* psw_diffuse = d_solar_diffuse_in.data();  Real* psw_absorbed = d_solar_absorbed.data();

    const bool ground_shadow_on = m_ibebal_config.ground_sees_shadow;
    const Real hemi_weight = ibebal::hemisphere_sample_weight(m_ibebal_config.view_az_bins, m_ibebal_config.view_el_bins);
    const int* pgs = d_ground_ray_start.data();  const int* pgf = d_ground_far_count.data();
    const unsigned int* pgl = d_ground_hit_list.data();  const int* pgr = d_ground_ray_list.data();
    Real* pground_lit_frac = d_ground_lit.data();

    if (!canopy_params.valid()) {
        ParallelFor(m_num_faces, [=] AMREX_GPU_DEVICE (int f) noexcept {
            psh[f] = 0.0; pdir[f] = 0.0; psw_diffuse[f] = 0.0; psw_absorbed[f] = 0.0; pground_lit_frac[f] = 0.0;
        });
        Gpu::streamSynchronize();
        m_current_sun.dni = 0.0;
        m_current_sun.diffuse_horizontal = 0.0;
        return;
    }

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpMax,
              ReduceOpSum, ReduceOpSum, ReduceOpSum> reduce_op;
    ReduceData<Real, Real, Real, Real, Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    const int nfab = static_cast<int>(m_fab_face_offsets.size()) - 1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(canopy_params.beam->local_size() == nfab,
        "sim.ibebal.radiativetransfer = two_stream: the two-stream beam holds another number of boxes than the faces' level");
    if (use_cell_sun) {
        const auto& beam_layout = canopy_params.beam->boxArray();
        bool layout_matches = geo_latitude->boxArray().size() == beam_layout.size() &&
                         geo_longitude->boxArray().size() == beam_layout.size() &&
                         geo_latitude->DistributionMap() == canopy_params.beam->DistributionMap() &&
                         geo_longitude->DistributionMap() == canopy_params.beam->DistributionMap();
        for (int n = 0; layout_matches && n < static_cast<int>(beam_layout.size()); ++n) {
            const Box& b = beam_layout[n];
            const Box& a = geo_latitude->boxArray()[n];
            const Box& o = geo_longitude->boxArray()[n];
            for (int d = 0; d < 2; ++d) {
                layout_matches = layout_matches && a.smallEnd(d) == b.smallEnd(d) && a.bigEnd(d) == b.bigEnd(d) &&
                            o.smallEnd(d) == b.smallEnd(d) && o.bigEnd(d) == b.bigEnd(d);
            }
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(layout_matches,
            "sim.ibebal: the MESO geo_latitude and geo_longitude fields do not cover the face columns");
    }
    for (MFIter mfi(*canopy_params.beam); mfi.isValid(); ++mfi) {
        const int f0 = m_fab_face_offsets[mfi.LocalIndex()];
        const int f1 = m_fab_face_offsets[mfi.LocalIndex() + 1];
        const auto beam = canopy_params.beam->const_array(mfi);
        const auto cosz = canopy_params.sun_incidence_cos->const_array(mfi);
        const auto flux = canopy_params.fluxes->const_array(mfi);
        const auto ground_reflect_val = ground_shadow_on ? canopy_params.ground_beam_albedo->const_array(mfi) : Array4<const Real>{};
        const auto lat = use_cell_sun ? geo_latitude->const_array(mfi) : Array4<const Real>{};
        const auto lon = use_cell_sun ? geo_longitude->const_array(mfi) : Array4<const Real>{};
        reduce_op.eval(f1 - f0, reduce_data, [=] AMREX_GPU_DEVICE (int m) noexcept -> ReduceTuple {
            const int f = f0 + m;
            const Real cz = cosz(pi[f], pj[f], 0);
            const DualStreamFaceSky sky = dual_stream_face_sky(pi[f], pj[f], pk[f], k0, pd[f], ps[f], beam, cosz, flux);
            const Real dni = sky.dni, horiz_diffuse = sky.face_diffuse_flux, reflect_beam = sky.shortwave_up;
            Real face_sun_x = sx, face_sun_y = sy, face_sun_z = sz;
            if (use_cell_sun) {
                ibebal::site_sun_vector(lat(pi[f], pj[f], 0), lon(pi[f], pj[f], 0),
                                          decl, base_hour_angle, face_sun_x, face_sun_y, face_sun_z);
            }
            const Real cos_incidence = pnx[f] * face_sun_x + pny[f] * face_sun_y + pnz[f] * face_sun_z;
            Real shadow = 0.0, direct = 0.0;
            if (face_sun_z > 0.0 && cos_incidence > 0.0 && dni > 0.0) {
                shadow = ibebal::trace_shadowed(pxf[f], pyf[f], pzf[f], face_sun_x, face_sun_y, face_sun_z, rm) ? 1.0 : 0.0;
                direct = dni * cos_incidence * (1.0 - shadow);
            }
            Real face_diffuse_flux;
            if (ground_shadow_on) {
                const bool beam_skyward = ibebal::has_ground_direct_upwelling(
                    face_sun_z, beam(pi[f], pj[f], dual_stream_column_base(pi[f], pj[f], ground_reflect_val)));
                const Real fgl = beam_skyward
                               ? ibebal::sun_visible_fraction(pi[f], pj[f], pgf[f], pgl + pgs[f], pgr + pgs[f],
                                                        pgs[f + 1] - pgs[f], hemi_weight,
                                                        face_sun_x, face_sun_y, face_sun_z, rm)
                               : Real(0.0);
                pground_lit_frac[f] = fgl;
                const Real share = beam_skyward ? dual_stream_ground_beam_share(pi[f], pj[f], k0, beam, flux, ground_reflect_val)
                                           : Real(0.0);
                face_diffuse_flux = pfs[f] * horiz_diffuse + (pfg[f] - (pfg[f] - fgl) * share) * reflect_beam;
            } else {
                face_diffuse_flux = pfs[f] * horiz_diffuse + pfg[f] * reflect_beam;
            }
            psh[f]  = shadow;
            pdir[f] = direct;
            psw_diffuse[f] = face_diffuse_flux;
            psw_absorbed[f] = (1.0 - palbedo[f]) * (direct + face_diffuse_flux);
            return {dni, horiz_diffuse, std::abs(cz - amrex::max(Real(0.0), face_sun_z)),
                    face_sun_x, face_sun_y, face_sun_z};
        });
    }
    Gpu::streamSynchronize();
    const auto rv = reduce_data.value(reduce_op);
    Real sums[2] = {amrex::get<0>(rv), amrex::get<1>(rv)};
    Real sun_dir_mismatch = amrex::get<2>(rv);
    Real sun_vec_totals[3] = {amrex::get<3>(rv), amrex::get<4>(rv), amrex::get<5>(rv)};
    ParallelDescriptor::ReduceRealSum(sums, 2);
    ParallelDescriptor::ReduceRealMax(sun_dir_mismatch);
    if (use_cell_sun) { ParallelDescriptor::ReduceRealSum(sun_vec_totals, 3); }
    const Real face_count_all = static_cast<Real>(m_num_faces_dir[0] + m_num_faces_dir[1] + m_num_faces_dir[2]);
    m_current_sun.dni       = (face_count_all > 0.0) ? sums[0] / face_count_all : Real(0.0);
    m_current_sun.diffuse_horizontal = (face_count_all > 0.0) ? sums[1] / face_count_all : Real(0.0);
    if (use_cell_sun && face_count_all > 0.0) {
        m_current_sun.sx = sun_vec_totals[0] / face_count_all;
        m_current_sun.sy = sun_vec_totals[1] / face_count_all;
        m_current_sun.sz = sun_vec_totals[2] / face_count_all;
        const Real norm = std::sqrt(m_current_sun.sx*m_current_sun.sx + m_current_sun.sy*m_current_sun.sy + m_current_sun.sz*m_current_sun.sz);
        if (norm > Real(0.0)) {
            m_current_sun.sx /= norm;
            m_current_sun.sy /= norm;
            m_current_sun.sz /= norm;
        }
        m_current_sun.zenith_angle = std::acos(amrex::max(Real(-1.0), amrex::min(Real(1.0), m_current_sun.sz)));
        m_current_sun.sun_bearing = std::atan2(m_current_sun.sx, m_current_sun.sy);
        if (m_current_sun.sun_bearing < 0.0) { m_current_sun.sun_bearing += 2.0 * PI; }
    }
    const Real mismatch_limit = (sizeof(Real) == 8) ? Real(1.e-4) : Real(1.e-3);
    if (sun_dir_mismatch > mismatch_limit) {
        Abort("sim.ibebal.radiativetransfer = two_stream: on level " + std::to_string(m_lev) + " the faces' sun (zenith_angle "
              + std::to_string(m_current_sun.zenith_angle * 180.0 / PI) + " deg) and the two-stream sweep's differ by up to "
              + std::to_string(sun_dir_mismatch) + " in the cosine of the zenith_angle angle (more than " + std::to_string(mismatch_limit)
              + "); check the canopy_params source time and per-column coordinates"
                " (sim.ibebal.solar_mode = two_stream, or fixed at sim.fixed_zenith_cosine)");
    }
    if (m_ibebal_config.debug) {
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " sun: zenith_angle=" << m_current_sun.zenith_angle * 180.0 / PI
                << " deg sun_bearing=" << m_current_sun.sun_bearing * 180.0 / PI << " deg s=(" << m_current_sun.sx << "," << m_current_sun.sy << ","
                << m_current_sun.sz << "); two-stream columns: mean DNI=" << m_current_sun.dni
                << " W/m2 mean diffuse_horizontal=" << m_current_sun.diffuse_horizontal << " W/m2 over the faces, largest sun gap "
                << sun_dir_mismatch << " in cos z\n";
    }
}

void
ImmersedFaceSet::evaluate_ground_shade (MultiFab& shadow, const MultiFab* geo_latitude,
                                  const MultiFab* geo_longitude) const
{
    const Real sx = m_current_sun.sx, sy = m_current_sun.sy, sz = m_current_sun.sz;
    const bool use_cell_sun = m_ibebal_config.solar_mode == "two_stream" && geo_latitude && geo_longitude;
    const Real decl = m_two_stream_sun.decl;
    const Real base_hour_angle = ibebal::day_fraction_hour_angle(m_two_stream_sun.frac_day, Real(0.0));
    if (use_cell_sun) {
        const auto& shadow_layout = shadow.boxArray();
        bool layout_matches = geo_latitude->boxArray().size() == shadow_layout.size() &&
                         geo_longitude->boxArray().size() == shadow_layout.size() &&
                         geo_latitude->DistributionMap() == shadow.DistributionMap() &&
                         geo_longitude->DistributionMap() == shadow.DistributionMap();
        for (int n = 0; layout_matches && n < static_cast<int>(shadow_layout.size()); ++n) {
            const Box& b = shadow_layout[n];
            const Box& a = geo_latitude->boxArray()[n];
            const Box& o = geo_longitude->boxArray()[n];
            for (int d = 0; d < 2; ++d) {
                layout_matches = layout_matches && a.smallEnd(d) == b.smallEnd(d) && a.bigEnd(d) == b.bigEnd(d) &&
                            o.smallEnd(d) == b.smallEnd(d) && o.bigEnd(d) == b.bigEnd(d);
            }
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(layout_matches,
            "sim.ibebal: the MESO geo_latitude and geo_longitude fields do not cover the ground-shadow columns");
    }
    const ibebal::ShadowColumnMap rm = ray_lookup();
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(shadow, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto out = shadow.array(mfi);
        const auto lat = use_cell_sun ? geo_latitude->const_array(mfi) : Array4<const Real>{};
        const auto lon = use_cell_sun ? geo_longitude->const_array(mfi) : Array4<const Real>{};
        ParallelFor(makeSlab(mfi.tilebox(), 2, 0), [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
            Real cell_sun_x = sx, cell_sun_y = sy, cell_sun_z = sz;
            if (use_cell_sun) {
                ibebal::site_sun_vector(lat(i, j, 0), lon(i, j, 0), decl, base_hour_angle,
                                          cell_sun_x, cell_sun_y, cell_sun_z);
            }
            out(i, j, 0) = ibebal::trace_shadowed(rm.column_mid_x(i), rm.column_mid_y(j), rm.ground(i, j),
                                              cell_sun_x, cell_sun_y, cell_sun_z, rm)
                         ? Real(1.0) : Real(0.0);
        });
    }
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::fill_rooftops (MultiFab& out, const iMultiFab& rooftop_id_map, bool include_fixed_terms, Real time)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(out.nComp() >= 5,
        "sim.ibebal.roof_sweep: the field of the roof_field holds fewer than five components");
    const int nfab = static_cast<int>(m_fab_face_offsets.size()) - 1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(out.local_size() == nfab && rooftop_id_map.local_size() == nfab,
        "sim.ibebal.roof_sweep: the field of the roof_field holds another number of boxes than the faces' level");
    if (!m_rooftop_lists_built) {
        std::vector<int> hi(m_num_faces), hj(m_num_faces), hk(m_num_faces), hd(m_num_faces), hs(m_num_faces), list;
        Gpu::copy(Gpu::deviceToHost, d_i.begin(), d_i.end(), hi.begin());
        Gpu::copy(Gpu::deviceToHost, d_j.begin(), d_j.end(), hj.begin());
        Gpu::copy(Gpu::deviceToHost, d_k.begin(), d_k.end(), hk.begin());
        Gpu::copy(Gpu::deviceToHost, d_face_dir.begin(), d_face_dir.end(), hd.begin());
        Gpu::copy(Gpu::deviceToHost, d_face_side.begin(), d_face_side.end(), hs.begin());
        Gpu::streamSynchronize();
        m_rooftop_offsets.assign(static_cast<size_t>(nfab) + 1, 0);
        for (MFIter mfi(rooftop_id_map); mfi.isValid(); ++mfi) {
            const int li = mfi.LocalIndex();
            IArrayBox cell(mfi.validbox(), 1, The_Pinned_Arena());
            Gpu::dtoh_memcpy(cell.dataPtr(), rooftop_id_map[mfi].dataPtr(), cell.nBytes());
            const auto rk = cell.const_array();
            m_rooftop_offsets[li] = static_cast<int>(list.size());
            for (int f = m_fab_face_offsets[li]; f < m_fab_face_offsets[li + 1]; ++f) {
                if (hd[f] == 2 && hs[f] < 0 && hk[f] == rk(hi[f], hj[f], 0)) { list.push_back(f); }
            }
            m_rooftop_offsets[li + 1] = static_cast<int>(list.size());
        }
        upload(d_rooftop_index, list);
        Gpu::streamSynchronize();
        m_rooftop_lists_built = true;
    }
    if (include_fixed_terms) { out.setVal(0.0, 0, 5, 0); }
    const int* prf = d_rooftop_index.data();
    const int* pi = d_i.data();  const int* pj = d_j.data();
    const Real* palbedo = d_reflectance.data();  const Real* pemiss = d_emittance.data();
    const Real* pT = d_skin_temp.data();
    const ibebal::ShadowColumnMap rm = ray_lookup();
    const SunSample current_sun = sun_sample_at(time);
    if (m_ibebal_config.solar_mode == "two_stream") { m_two_stream_sun.set = false; }
    const Real sx = current_sun.sx, sy = current_sun.sy, sz = current_sun.sz;
    const Real* pxf = d_face_x.data();  const Real* pyf = d_face_y.data();  const Real* pzf = d_face_z.data();
    for (MFIter mfi(out); mfi.isValid(); ++mfi) {
        const int r0 = m_rooftop_offsets[mfi.LocalIndex()];
        const int r1 = m_rooftop_offsets[mfi.LocalIndex() + 1];
        if (r1 == r0) { continue; }
        const auto o = out.array(mfi);
        ParallelFor(r1 - r0, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = prf[r0 + m];
            if (include_fixed_terms) {
                o(pi[f], pj[f], 0, 0) = Real(1.0);
                o(pi[f], pj[f], 0, 1) = palbedo[f];
                o(pi[f], pj[f], 0, 2) = pemiss[f];
            }
            o(pi[f], pj[f], 0, 3) = pT[f];
            const bool shaded = sz > Real(0.0) && ibebal::trace_shadowed(pxf[f], pyf[f], pzf[f], sx, sy, sz, rm);
            o(pi[f], pj[f], 0, 4) = shaded ? Real(0.0) : Real(1.0);
        });
    }
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::compute_wall_components (MultiFab& out, bool include_view)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_hit_lists_built,
        "sim.ibebal.ground_sees_sky: the walls' share of the ground's view needs the faces' ground landings; call"
        " ImmersedFaceSet::estimate_sky_visibility() first");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(out.nComp() >= WALL_NCOMP,
        "sim.ibebal.ground_sees_sky: the field of the walls' share holds fewer than three components");
    const int c0 = include_view ? WALL_VIEW : WALL_SOLAR;
    const int nc = WALL_NCOMP - c0;
    out.setVal(0.0, c0, nc, 0);
    const ibebal::ShadowColumnMap rm = ray_lookup();
    if (!m_ground_patch_built) {
        std::vector<int> mine;
        if (m_num_faces > 0 && m_ray_region.ok()) {
            std::vector<int> hi(m_num_faces), hj(m_num_faces), start(static_cast<size_t>(m_num_faces) + 1);
            std::vector<unsigned int> land(d_ground_hit_list.size());
            Gpu::copy(Gpu::deviceToHost, d_i.begin(), d_i.end(), hi.begin());
            Gpu::copy(Gpu::deviceToHost, d_j.begin(), d_j.end(), hj.begin());
            Gpu::copy(Gpu::deviceToHost, d_ground_ray_start.begin(), d_ground_ray_start.end(), start.begin());
            Gpu::copy(Gpu::deviceToHost, d_ground_hit_list.begin(), d_ground_hit_list.end(), land.begin());
            Gpu::streamSynchronize();
            Box reached;
            for (int f = 0; f < m_num_faces; ++f) {
                for (int n = start[f]; n < start[f + 1]; ++n) {
                    int di = 0, dj = 0;
                    ibebal::decode_landing_offset(land[n], di, dj);
                    int ci = hi[f] + di, cj = hj[f] + dj;
                    if (!rm.locate(ci, cj)) { continue; }
                    const Box col(IntVect(ci, cj, 0), IntVect(ci, cj, 0));
                    if (reached.ok()) { reached.minBox(col); } else { reached = col; }
                }
            }
            if (reached.ok()) {
                mine = { reached.smallEnd(0), reached.smallEnd(1), reached.bigEnd(0), reached.bigEnd(1),
                         ParallelDescriptor::MyProc() };
            }
        }
        const std::vector<int> all = replicate_to_ranks(mine);
        BoxList bl;
        Vector<int> pmap;
        for (size_t n = 0; n + 5 <= all.size(); n += 5) {
            bl.push_back(Box(IntVect(all[n], all[n + 1], 0), IntVect(all[n + 2], all[n + 3], 0)));
            pmap.push_back(all[n + 4]);
        }
        m_ground_patch.clear();
        if (!bl.isEmpty()) { m_ground_patch.define(BoxArray(std::move(bl)), DistributionMapping(pmap), WALL_NCOMP, 0); }
        m_ground_patch_built = true;
    }
    if (m_ground_patch.boxArray().empty()) { return; }
    m_ground_patch.setVal(0.0);
    if (m_ground_patch.local_size() > 0) {
        const auto p = m_ground_patch.array(m_ground_patch.IndexArray()[0]);
        const Real inv_hemi_weight = ibebal::hemisphere_sample_weight(m_ibebal_config.view_az_bins, m_ibebal_config.view_el_bins);
        const Real reciprocal_column_area = Real(1.0) / (m_grid_spacing[0] * m_grid_spacing[1]);
        const Real sigma = ibebal::STEFAN_BOLTZ;
        const int* pi = d_i.data();  const int* pj = d_j.data();
        const int* pgs = d_ground_ray_start.data();  const int* pgr = d_ground_ray_list.data();
        const unsigned int* pgl = d_ground_hit_list.data();
        const Real* pface_area = d_face_area.data();  const Real* palbedo = d_reflectance.data();  const Real* pemiss = d_emittance.data();
        const Real* pdir = d_solar_direct_in.data();  const Real* psw_diffuse = d_solar_diffuse_in.data();
        const Real* pT = d_skin_temp.data();  const Real* plw = d_thermal_down_in.data();
        ParallelFor(m_num_faces, [=] AMREX_GPU_DEVICE (int f) noexcept {
            if (pgs[f + 1] == pgs[f]) { return; }
            const Real sw_radiosity = palbedo[f] * (pdir[f] + psw_diffuse[f]);
            const Real lw_radiosity = pemiss[f] * sigma * pT[f] * pT[f] * pT[f] * pT[f] + (Real(1.0) - pemiss[f]) * plw[f];
            const Real ray_area_share = pface_area[f] * inv_hemi_weight * reciprocal_column_area;
            for (int n = pgs[f]; n < pgs[f + 1]; ++n) {
                int di = 0, dj = 0;
                ibebal::decode_landing_offset(pgl[n], di, dj);
                int ci = pi[f] + di, cj = pj[f] + dj;
                if (!rm.locate(ci, cj)) { continue; }
                const Real w = ray_area_share * static_cast<Real>(pgr[n]);
                if (include_view) { HostDevice::Atomic::Add(&p(ci, cj, 0, WALL_VIEW), w); }
                HostDevice::Atomic::Add(&p(ci, cj, 0, WALL_SOLAR), w * sw_radiosity);
                HostDevice::Atomic::Add(&p(ci, cj, 0, WALL_THERMAL), w * lw_radiosity);
            }
        });
        Gpu::streamSynchronize();
    }
    out.ParallelAdd(m_ground_patch, c0, c0, nc, IntVect(0), IntVect(0), m_geom.periodicity());
}

void
ImmersedFaceSet::spread_field (const Gpu::DeviceVector<Real>& v, MultiFab& out) const
{
    MultiFab cnt(out.boxArray(), out.DistributionMap(), 1, 0);
    cnt.setVal(0.0);
    out.setVal(0.0);
    const int* pi = d_i.data();  const int* pj = d_j.data();  const int* pk = d_k.data();
    const Real* pv = v.data();
    for (MFIter mfi(out); mfi.isValid(); ++mfi) {
        const int f0 = m_fab_face_offsets[mfi.LocalIndex()];
        const int f1 = m_fab_face_offsets[mfi.LocalIndex() + 1];
        auto const& n = cnt.array(mfi);
        auto const& o = out.array(mfi);
        ParallelFor(f1 - f0, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = f0 + m;
            Gpu::Atomic::AddNoRet(&n(pi[f], pj[f], pk[f]), Real(1.0));
            Gpu::Atomic::AddNoRet(&o(pi[f], pj[f], pk[f]), pv[f]);
        });
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (n(i, j, k) > 0.0) { o(i, j, k) /= n(i, j, k); }
        });
    }
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::write_face_table (const std::string& prefix) const
{
    const int nf = m_num_faces;
    auto host = [&](const Gpu::DeviceVector<Real>& d) {
        std::vector<Real> h(nf);
        Gpu::copy(Gpu::deviceToHost, d.begin(), d.end(), h.begin());
        return h;
    };
    auto host_int_copy = [&](const Gpu::DeviceVector<int>& d) {
        std::vector<int> h(nf);
        Gpu::copy(Gpu::deviceToHost, d.begin(), d.end(), h.begin());
        return h;
    };
    const auto i = host_int_copy(d_i), j = host_int_copy(d_j), k = host_int_copy(d_k), dir = host_int_copy(d_face_dir), side = host_int_copy(d_face_side), bid = host_int_copy(d_building_id);
    const auto xf = host(d_face_x), yf = host(d_face_y), zf = host(d_face_z), area = host(d_face_area);
    const auto fs = host(d_sky_view), fg = host(d_ground_view), fb = host(d_building_view);
    const bool ground_shadow_on = m_ibebal_config.ground_sees_shadow;
    const auto fgl = ground_shadow_on ? host(d_ground_lit) : std::vector<Real>{};
    const auto sh = host(d_shade_fraction), sdir = host(d_solar_direct_in), sw_diffuse_host = host(d_solar_diffuse_in), sw_absorbed_host = host(d_solar_absorbed);
    const auto T = host(d_skin_temp), Ta = host(d_air_temp), lw_down_host = host(d_thermal_down_in), lwn = host(d_longwave_net);
    const auto th = host(d_air_potential_temp), rho = host(d_air_density), Ut = host(d_tangent_wind), us = host(d_friction_speed), H = host(d_H);
    const auto mat = host_int_copy(d_material);
    const auto alb = host(d_reflectance), emi = host(d_emittance), kk = host(d_conductivity), rc = host(d_heat_capacity), thk = host(d_layer_depth), G = host(d_G);
    const auto Hc = host(d_sensible_coeff), Qx = host(d_external_heat), LE = host(d_latent_flux), lwe = host(d_thermal_ext), res = host(d_balance_error);
    const auto nit = host_int_copy(d_iter_count);
    const auto ws = host(d_conv_velocity), ol = host(d_mo_len), zi = host(d_inversion_z), hb = host(d_mixing_depth);
    const int nl = num_slab_layers();
    std::vector<Real> slab(static_cast<size_t>(nf) * nl);
    Gpu::copy(Gpu::deviceToHost, d_slab_temp.begin(), d_slab_temp.end(), slab.begin());
    Gpu::streamSynchronize();
    std::ofstream f(prefix + ".rank" + std::to_string(ParallelDescriptor::MyProc()) + ".csv");
    f << "i,j,k,dir,side,bid,x_m,y_m,z_m,area_m2,f_sky,f_ground,bldg_frac," << (ground_shadow_on ? "f_ground_lit," : "")
      << "shadow,SW_direct_in,SW_diffuse_in,SW_gain,top_boundary_temp,T_air,LW_in,LW_net,"
         "theta_ambient,rho,U_tan,ustar,H,mat,shortwave_refl,emit_factor,conduct_coef,vol_heat_cap,slab_depth,G,T_slab_top,T_slab_bottom,"
         "H_coeff,Q_ext,LE,LW_incident,resid,iter_count,w_scale,MoLen,z_i,h_bld";
    for (int l = 0; l < nl; ++l) { f << ",T_slab_" << l; }
    f << "\n";
    f << std::setprecision(12);
    for (int n = 0; n < nf; ++n) {
        f << i[n] << "," << j[n] << "," << k[n] << "," << dir[n] << "," << side[n] << "," << bid[n] << ","
          << xf[n] << "," << yf[n] << "," << zf[n] << "," << area[n] << ","
          << fs[n] << "," << fg[n] << "," << fb[n] << ",";
        if (ground_shadow_on) { f << fgl[n] << ","; }
        f << sh[n] << ","
          << sdir[n] << "," << sw_diffuse_host[n] << "," << sw_absorbed_host[n] << "," << T[n] << ","
          << Ta[n] << "," << lw_down_host[n] << "," << lwn[n] << ","
          << th[n] << "," << rho[n] << "," << Ut[n] << "," << us[n] << "," << H[n] << ","
          << mat[n] << "," << alb[n] << "," << emi[n] << "," << kk[n] << "," << rc[n] << "," << thk[n] << ","
          << G[n] << "," << slab[static_cast<size_t>(n) * nl] << "," << slab[static_cast<size_t>(n) * nl + nl - 1] << ","
          << Hc[n] << "," << Qx[n] << "," << LE[n] << "," << lwe[n] << "," << res[n] << "," << nit[n]
          << "," << ws[n] << "," << ol[n] << "," << zi[n] << "," << hb[n];
        for (int l = 0; l < nl; ++l) { f << "," << slab[static_cast<size_t>(n) * nl + l]; }
        f << "\n";
    }
}

void
ImmersedFaceSet::emit_debug_summary () const
{
    const int nl = num_slab_layers();
    Print() << "[IBSEB DEBUG] lev=" << m_lev << " inputs: slab_layer_count=" << nl
            << " T_surface_init=" << m_ibebal_config.T_surface_init << " K"
            << " T_room=" << m_ibebal_config.T_room << " K"
            << " report_path=" << m_ibebal_config.report_path << " csv_int=" << m_ibebal_config.csv_int << "\n";
    Print() << "[IBSEB DEBUG] lev=" << m_lev << " global faces=" << (m_num_faces_dir[0] + m_num_faces_dir[1] + m_num_faces_dir[2])
            << " (x=" << m_num_faces_dir[0] << " y=" << m_num_faces_dir[1] << " z=" << m_num_faces_dir[2] << ")"
            << " area=" << m_total_area << " m2 building_mask=" << m_num_buildings << "\n";
    for (int b = 1; b <= m_num_buildings; ++b) {
        Print() << "[IBSEB DEBUG]   building " << b << ": columns=" << m_building_col_count[b]
                << " i=[" << m_building_ilo[b] << "," << m_building_ihi[b] << "]"
                << " j=[" << m_building_jlo[b] << "," << m_building_jhi[b] << "]"
                << " faces=" << m_building_face_count[b] << " area=" << m_building_area[b] << " m2\n";
    }
    const int nfab = static_cast<int>(m_fab_face_offsets.size()) - 1;
    const size_t bytes = static_cast<size_t>(m_num_faces) *
        (7 * sizeof(int) + (11 + static_cast<size_t>(nl)) * sizeof(Real));
    size_t lookup_cell_total = static_cast<size_t>(m_ray_region.ok() ? m_ray_region.numPts() : 0);
    const size_t ints_per_column = m_building_labels.ok() ? 2 : 1;
    for (MFIter mfi(m_column_top_index); mfi.isValid(); ++mfi) {
        lookup_cell_total += ints_per_column * static_cast<size_t>(m_column_top_index[mfi].box().numPts());
    }
    const size_t map_memory_size = lookup_cell_total * sizeof(int);
    std::ostringstream os;
    os << "[IBSEB DEBUG] lev=" << m_lev << " rank " << ParallelDescriptor::MyProc()
       << ": faces=" << m_num_faces << " over " << nfab << " fab(s), device memory "
       << bytes / 1024.0 << " kB for the faces, " << map_memory_size / 1024.0 << " kB for the ray map; fab ranges:";
    for (int f = 0; f < nfab; ++f) { os << " [" << m_fab_face_offsets[f] << "," << m_fab_face_offsets[f + 1] << ")"; }
    AllPrint() << os.str() << "\n";
}

void
ImmersedFaceSet::spread_diagnostics (MultiFab& nfaces, MultiFab& skin_tmp_fab) const
{
    nfaces.setVal(0.0);
    skin_tmp_fab.setVal(0.0);
    const int* pi = d_i.data();  const int* pj = d_j.data();  const int* pk = d_k.data();
    const Real* pT = d_skin_temp.data();
    for (MFIter mfi(nfaces); mfi.isValid(); ++mfi) {
        const int f0 = m_fab_face_offsets[mfi.LocalIndex()];
        const int f1 = m_fab_face_offsets[mfi.LocalIndex() + 1];
        auto const& n = nfaces.array(mfi);
        auto const& t = skin_tmp_fab.array(mfi);
        ParallelFor(f1 - f0, [=] AMREX_GPU_DEVICE (int m) noexcept {
            const int f = f0 + m;
            Gpu::Atomic::AddNoRet(&n(pi[f], pj[f], pk[f]), Real(1.0));
            Gpu::Atomic::AddNoRet(&t(pi[f], pj[f], pk[f]), pT[f]);
        });
        const Box& bx = mfi.validbox();
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (n(i, j, k) > 0.0) { t(i, j, k) /= n(i, j, k); }
        });
    }
    Gpu::streamSynchronize();
}

namespace {

Long face_serial_id (int ir, int jr, int kr, int dir, int side, int ny, int nz)
{
    return ((static_cast<Long>(ir) * ny + jr) * nz + kr) * 6 + dir * 2 + (side > 0 ? 1 : 0);
}

std::array<int, 5> face_from_serial (Long key, int ny, int nz)
{
    std::array<int, 5> f{};
    f[4] = (key % 2 == 1) ? 1 : -1;
    f[3] = static_cast<int>((key / 2) % 3);
    Long cell = key / 6;
    f[2] = static_cast<int>(cell % nz); cell /= nz;
    f[1] = static_cast<int>(cell % ny); cell /= ny;
    f[0] = static_cast<int>(cell);
    return f;
}

void tally_per_rank (int local_count, std::vector<int>& counts, std::vector<int>& disp)
{
    const bool io = ParallelDescriptor::IOProcessor();
    const int nranks = ParallelDescriptor::NProcs();
    counts.assign(io ? nranks : 0, 0);
    disp.assign(io ? nranks : 0, 0);
    ParallelDescriptor::Gather(&local_count, 1, counts.data(), 1, ParallelDescriptor::IOProcessorNumber());
    if (io) {
        Long run = 0;
        for (int r = 0; r < nranks; ++r) { disp[r] = static_cast<int>(run); run += counts[r]; }
    }
}

constexpr Long face_file_magic = 0x0102030405060708LL;

void widen_counts (const std::vector<int>& counts, const std::vector<int>& disp, int vals_per_face,
                   std::vector<int>& scaled_counts, std::vector<int>& scaled_disp)
{
    scaled_counts.resize(counts.size()); scaled_disp.resize(disp.size());
    for (size_t r = 0; r < counts.size(); ++r) { scaled_counts[r] = counts[r] * vals_per_face; scaled_disp[r] = disp[r] * vals_per_face; }
}

}

void
ImmersedFaceSet::save_face_state (const std::string& file) const
{
    const int nl = num_slab_layers();
    const int vals_per_face = 2 + nl;
    const int nf = m_num_faces;
    const bool io = ParallelDescriptor::IOProcessor();
    const int root = ParallelDescriptor::IOProcessorNumber();

    std::vector<int> h_i(nf), h_j(nf), h_k(nf), h_face_axis(nf), h_face_sign(nf);
    std::vector<Real> h_T(nf), h_H(nf), h_S(static_cast<size_t>(nf) * nl);
    Gpu::copy(Gpu::deviceToHost, d_i.begin(), d_i.end(), h_i.begin());
    Gpu::copy(Gpu::deviceToHost, d_j.begin(), d_j.end(), h_j.begin());
    Gpu::copy(Gpu::deviceToHost, d_k.begin(), d_k.end(), h_k.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_dir.begin(), d_face_dir.end(), h_face_axis.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_side.begin(), d_face_side.end(), h_face_sign.begin());
    Gpu::copy(Gpu::deviceToHost, d_skin_temp.begin(), d_skin_temp.end(), h_T.begin());
    Gpu::copy(Gpu::deviceToHost, d_H.begin(), d_H.end(), h_H.begin());
    Gpu::copy(Gpu::deviceToHost, d_slab_temp.begin(), d_slab_temp.end(), h_S.begin());
    Gpu::streamSynchronize();

    std::vector<Long> local_serial_ids(nf);
    for (int n = 0; n < nf; ++n) {
        local_serial_ids[n] = face_serial_id(h_i[n] - m_domain_low[0], h_j[n] - m_domain_low[1], h_k[n] - m_domain_low[2],
                             h_face_axis[n], h_face_sign[n], m_cells_y, m_cells_z);
    }
    std::vector<int> order(nf);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&] (int a, int b) { return local_serial_ids[a] < local_serial_ids[b]; });
    std::vector<Long> key(nf);
    std::vector<double> val(static_cast<size_t>(nf) * vals_per_face);
    for (int m = 0; m < nf; ++m) {
        const int n = order[m];
        key[m] = local_serial_ids[n];
        double* r = &val[static_cast<size_t>(m) * vals_per_face];
        r[0] = static_cast<double>(h_T[n]);
        r[1] = static_cast<double>(h_H[n]);
        for (int l = 0; l < nl; ++l) { r[2 + l] = static_cast<double>(h_S[static_cast<size_t>(n) * nl + l]); }
    }

    std::vector<int> counts, disp, scaled_counts, scaled_disp;
    tally_per_rank(nf, counts, disp);
    widen_counts(counts, disp, vals_per_face, scaled_counts, scaled_disp);
    Long ntot = 0;
    for (int c : counts) { ntot += c; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ntot * vals_per_face < std::numeric_limits<int>::max(),
                                     "sim.ibebal: too many face records for one checkpoint file");
    std::vector<Long>   gathered_serial_ids(io ? ntot : 0);
    std::vector<double> gathered_records(io ? ntot * vals_per_face : 0);
    ParallelDescriptor::Gatherv(key.data(), nf, gathered_serial_ids.data(), counts, disp, root);
    ParallelDescriptor::Gatherv(val.data(), nf * vals_per_face, gathered_records.data(), scaled_counts, scaled_disp, root);

    if (io) {
        std::vector<Long> perm(ntot);
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(), [&] (Long a, Long b) { return gathered_serial_ids[a] < gathered_serial_ids[b]; });
        for (Long m = 1; m < ntot; ++m) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gathered_serial_ids[perm[m]] != gathered_serial_ids[perm[m - 1]],
                                             "sim.ibebal: two faces of the level share a checkpoint key");
        }
        std::vector<Long>   sorted_serial_ids(ntot);
        std::vector<double> sorted_records(static_cast<size_t>(ntot) * vals_per_face);
        for (Long m = 0; m < ntot; ++m) {
            sorted_serial_ids[m] = gathered_serial_ids[perm[m]];
            std::copy_n(&gathered_records[static_cast<size_t>(perm[m]) * vals_per_face], vals_per_face, &sorted_records[static_cast<size_t>(m) * vals_per_face]);
        }
        std::ofstream f(file, std::ofstream::out | std::ofstream::trunc | std::ofstream::binary);
        if (!f) { Abort("sim.ibebal: cannot open " + file + " for writing"); }
        f << "IBSEBFaces 1 " << ntot << " " << nl << " " << m_cells_x << " " << m_cells_y << " " << m_cells_z << "\n";
        const Long marker = face_file_magic;
        f.write(reinterpret_cast<const char*>(&marker), sizeof(Long));
        f.write(reinterpret_cast<const char*>(sorted_serial_ids.data()), static_cast<std::streamsize>(ntot * sizeof(Long)));
        f.write(reinterpret_cast<const char*>(sorted_records.data()), static_cast<std::streamsize>(sorted_records.size() * sizeof(double)));
        if (!f) { Abort("sim.ibebal: writing " + file + " failed"); }
        if (m_ibebal_config.debug) {
            Print() << "[IBSEB DEBUG] lev=" << m_lev << " face state saved: " << ntot << " records x "
                    << vals_per_face << " values (" << ntot * vals_per_face << " values, "
                    << ntot * (sizeof(Long) + vals_per_face * sizeof(double)) << " bytes of records) to " << file << "\n";
        }
    }
}

void
ImmersedFaceSet::load_face_state (const std::string& file)
{
    const int nl = num_slab_layers();
    const int vals_per_face = 2 + nl;
    const int nf = m_num_faces;
    const bool io = ParallelDescriptor::IOProcessor();
    const int root = ParallelDescriptor::IOProcessorNumber();

    enum : Long { ok = 1, file_unreadable, corrupt_preamble, endian_mismatch, file_truncated, unsorted };
    const Long level_face_total = m_num_faces_dir[0] + m_num_faces_dir[1] + m_num_faces_dir[2];
    std::array<Long, 6> hdr{};
    std::vector<Long>   file_serial_ids;
    std::vector<double> tval;
    if (io) {
        std::ifstream f(file, std::ifstream::in | std::ifstream::binary);
        std::string tag;
        int version = 0;
        Long marker = 0;
        if (!f) {
            hdr[5] = file_unreadable;
        } else if (!(f >> tag >> version >> hdr[0] >> hdr[1] >> hdr[2] >> hdr[3] >> hdr[4])
                   || tag != "IBSEBFaces" || version != 1 || hdr[0] < 0) {
            hdr[5] = corrupt_preamble;
        } else {
            f.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            f.read(reinterpret_cast<char*>(&marker), sizeof(Long));
            if (!f || marker != face_file_magic) {
                hdr[5] = endian_mismatch;
            } else if (hdr[1] != nl || hdr[2] != m_cells_x || hdr[3] != m_cells_y || hdr[4] != m_cells_z || hdr[0] != level_face_total) {
                hdr[5] = ok;
            } else {
                const Long n = hdr[0];
                file_serial_ids.resize(n);
                tval.resize(static_cast<size_t>(n) * vals_per_face);
                f.read(reinterpret_cast<char*>(file_serial_ids.data()), static_cast<std::streamsize>(n * sizeof(Long)));
                f.read(reinterpret_cast<char*>(tval.data()), static_cast<std::streamsize>(tval.size() * sizeof(double)));
                hdr[5] = f ? ok : file_truncated;
                for (Long m = 1; hdr[5] == ok && m < n; ++m) {
                    if (file_serial_ids[m] <= file_serial_ids[m - 1]) { hdr[5] = unsorted; }
                }
            }
        }
    }
    ParallelDescriptor::Bcast(hdr.data(), hdr.size(), root);
    switch (hdr[5]) {
    case ok: break;
    case file_unreadable: Abort("sim.ibebal: cannot open " + file + " for reading"); break;
    case corrupt_preamble:  Abort("sim.ibebal: " + file + " is not a face-state file of this ATMSIM (its first line should read"
                            " 'IBSEBFaces 1 <faces> <layers> <nx> <ny> <nz>')"); break;
    case endian_mismatch:  Abort("sim.ibebal: " + file + " was written on a machine with another byte order or integer"
                            " width; restart from a checkpoint written on this kind of machine"); break;
    case file_truncated:   Abort("sim.ibebal: " + file + " ends before the " + std::to_string(hdr[0])
                            + " records its header announces"); break;
    default:          Abort("sim.ibebal: the face keys of " + file + " are not in ascending order"); break;
    }
    if (hdr[1] != nl) {
        Abort("sim.ibebal: " + file + " holds " + std::to_string(hdr[1]) + " slab layers per face; the deck sets"
              " sim.ibebal.slab_layer_count = " + std::to_string(nl) + ". Restart with the checkpoint's value.");
    }
    if (hdr[2] != m_cells_x || hdr[3] != m_cells_y || hdr[4] != m_cells_z) {
        Abort("sim.ibebal: " + file + " was written for a different domain (" + std::to_string(hdr[2]) + " x "
              + std::to_string(hdr[3]) + " x " + std::to_string(hdr[4]) + " cells against " + std::to_string(m_cells_x)
              + " x " + std::to_string(m_cells_y) + " x " + std::to_string(m_cells_z) + " here)");
    }
    if (hdr[0] != level_face_total) {
        Abort("sim.ibebal: " + file + " was written for a different building layout (" + std::to_string(hdr[0])
              + " faces against the " + std::to_string(level_face_total)
              + " the solid_mask gives); restart from a checkpoint of the same building_mask");
    }

    const Long ntot = hdr[0];

    std::vector<int> h_i(nf), h_j(nf), h_k(nf), h_face_axis(nf), h_face_sign(nf);
    Gpu::copy(Gpu::deviceToHost, d_i.begin(), d_i.end(), h_i.begin());
    Gpu::copy(Gpu::deviceToHost, d_j.begin(), d_j.end(), h_j.begin());
    Gpu::copy(Gpu::deviceToHost, d_k.begin(), d_k.end(), h_k.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_dir.begin(), d_face_dir.end(), h_face_axis.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_side.begin(), d_face_side.end(), h_face_sign.begin());
    Gpu::streamSynchronize();
    std::vector<Long> key(nf);
    for (int n = 0; n < nf; ++n) {
        key[n] = face_serial_id(h_i[n] - m_domain_low[0], h_j[n] - m_domain_low[1], h_k[n] - m_domain_low[2],
                          h_face_axis[n], h_face_sign[n], m_cells_y, m_cells_z);
    }
    std::vector<int> counts, disp, scaled_counts, scaled_disp;
    tally_per_rank(nf, counts, disp);
    widen_counts(counts, disp, vals_per_face, scaled_counts, scaled_disp);
    std::vector<Long> gathered_serial_ids(io ? ntot : 0);
    ParallelDescriptor::Gatherv(key.data(), nf, gathered_serial_ids.data(), counts, disp, root);

    std::vector<double> gathered_records(io ? ntot * vals_per_face : 0);
    std::array<Long, 2> missing{0, -1};
    if (io) {
        for (Long m = 0; m < ntot; ++m) {
            const auto it = std::lower_bound(file_serial_ids.begin(), file_serial_ids.end(), gathered_serial_ids[m]);
            if (it == file_serial_ids.end() || *it != gathered_serial_ids[m]) {
                if (missing[0] == 0) { missing[1] = gathered_serial_ids[m]; }
                ++missing[0];
                continue;
            }
            const Long t = it - file_serial_ids.begin();
            std::copy_n(&tval[static_cast<size_t>(t) * vals_per_face], vals_per_face, &gathered_records[static_cast<size_t>(m) * vals_per_face]);
        }
    }
    ParallelDescriptor::Bcast(missing.data(), missing.size(), root);
    if (missing[0] > 0) {
        const auto fc = face_from_serial(missing[1], m_cells_y, m_cells_z);
        Abort("sim.ibebal: " + file + " was written for a different building layout (" + std::to_string(missing[0])
              + " faces of this solid_mask have no record there, the first at i=" + std::to_string(fc[0] + m_domain_low[0])
              + " j=" + std::to_string(fc[1] + m_domain_low[1]) + " k=" + std::to_string(fc[2] + m_domain_low[2])
              + " dir=" + std::to_string(fc[3]) + " side=" + std::to_string(fc[4])
              + "); restart from a checkpoint of the same building_mask");
    }

    std::vector<double> val(static_cast<size_t>(nf) * vals_per_face);
#ifdef AMREX_USE_MPI
    BL_MPI_REQUIRE(Distribute_uneven(gathered_records.data(), scaled_counts.data(), scaled_disp.data(), MPI_DOUBLE,
                                val.data(), nf * vals_per_face, MPI_DOUBLE, root, ParallelDescriptor::Communicator()));
#else
    val = gathered_records;
#endif
    std::vector<Real> h_T(nf), h_H(nf), h_S(static_cast<size_t>(nf) * nl);
    for (int n = 0; n < nf; ++n) {
        const double* r = &val[static_cast<size_t>(n) * vals_per_face];
        h_T[n] = static_cast<Real>(r[0]);
        h_H[n] = static_cast<Real>(r[1]);
        for (int l = 0; l < nl; ++l) { h_S[static_cast<size_t>(n) * nl + l] = static_cast<Real>(r[2 + l]); }
    }
    Gpu::copy(Gpu::hostToDevice, h_T.begin(), h_T.end(), d_skin_temp.begin());
    Gpu::copy(Gpu::hostToDevice, h_H.begin(), h_H.end(), d_H.begin());
    Gpu::copy(Gpu::hostToDevice, h_S.begin(), h_S.end(), d_slab_temp.begin());
    Gpu::streamSynchronize();
    if (m_ibebal_config.debug) {
        Real tmin = 1.0e30, tmax = -1.0e30;
        for (int n = 0; n < nf; ++n) { tmin = std::min(tmin, h_T[n]); tmax = std::max(tmax, h_T[n]); }
        ParallelDescriptor::ReduceRealMin(tmin);
        ParallelDescriptor::ReduceRealMax(tmax);
        Print() << "[IBSEB DEBUG] lev=" << m_lev << " face state loaded: " << ntot << " records from " << file
                << ", top_boundary_temp in [" << tmin << ", " << tmax << "] K\n";
    }
}

ImmersedFaceSet::RegridSnapshot
ImmersedFaceSet::capture_regrid_snapshot () const
{
    RegridSnapshot state;
    state.num_slab_layers = num_slab_layers();
    state.nx = m_cells_x; state.ny = m_cells_y; state.nz = m_cells_z;
    state.face_total = m_num_faces_dir[0] + m_num_faces_dir[1] + m_num_faces_dir[2];
    if (state.face_total == 0) { return state; }
    const int nf = m_num_faces;
    const int vals_per_face = 2 + state.num_slab_layers;
    const bool io = ParallelDescriptor::IOProcessor();
    const int root = ParallelDescriptor::IOProcessorNumber();

    std::vector<int> hi(nf), hj(nf), hk(nf), hd(nf), hs(nf);
    std::vector<Real> ht(nf), hh(nf), slab(static_cast<size_t>(nf) * state.num_slab_layers);
    Gpu::copy(Gpu::deviceToHost, d_i.begin(), d_i.end(), hi.begin());
    Gpu::copy(Gpu::deviceToHost, d_j.begin(), d_j.end(), hj.begin());
    Gpu::copy(Gpu::deviceToHost, d_k.begin(), d_k.end(), hk.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_dir.begin(), d_face_dir.end(), hd.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_side.begin(), d_face_side.end(), hs.begin());
    Gpu::copy(Gpu::deviceToHost, d_skin_temp.begin(), d_skin_temp.end(), ht.begin());
    Gpu::copy(Gpu::deviceToHost, d_H.begin(), d_H.end(), hh.begin());
    Gpu::copy(Gpu::deviceToHost, d_slab_temp.begin(), d_slab_temp.end(), slab.begin());
    Gpu::streamSynchronize();

    std::vector<Long> key(nf);
    std::vector<double> val(static_cast<size_t>(nf) * vals_per_face);
    for (int n = 0; n < nf; ++n) {
        key[n] = face_serial_id(hi[n] - m_domain_low[0], hj[n] - m_domain_low[1], hk[n] - m_domain_low[2],
                          hd[n], hs[n], m_cells_y, m_cells_z);
        double* r = &val[static_cast<size_t>(n) * vals_per_face];
        r[0] = ht[n]; r[1] = hh[n];
        for (int l = 0; l < state.num_slab_layers; ++l) { r[2+l] = slab[static_cast<size_t>(n) * state.num_slab_layers + l]; }
    }
    std::vector<int> counts, disp, scaled_counts, scaled_disp;
    tally_per_rank(nf, counts, disp);
    widen_counts(counts, disp, vals_per_face, scaled_counts, scaled_disp);
    Long total = 0;
    for (int c : counts) { total += c; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total * vals_per_face < std::numeric_limits<int>::max(),
                                     "sim.ibebal: too many face records to transfer on regrid");
    std::vector<Long> gathered_serial_ids(io ? total : 0);
    std::vector<double> gathered_records(io ? static_cast<size_t>(total) * vals_per_face : 0);
    ParallelDescriptor::Gatherv(key.data(), nf, gathered_serial_ids.data(), counts, disp, root);
    ParallelDescriptor::Gatherv(val.data(), nf * vals_per_face, gathered_records.data(), scaled_counts, scaled_disp, root);
    if (io) {
        std::vector<Long> order(total);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&] (Long a, Long b) { return gathered_serial_ids[a] < gathered_serial_ids[b]; });
        state.keys.resize(total);
        state.values.resize(static_cast<size_t>(total) * vals_per_face);
        for (Long m = 0; m < total; ++m) {
            if (m > 0) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gathered_serial_ids[order[m]] != gathered_serial_ids[order[m-1]],
                                                 "sim.ibebal: duplicate face key before regrid");
            }
            state.keys[m] = gathered_serial_ids[order[m]];
            std::copy_n(&gathered_records[static_cast<size_t>(order[m]) * vals_per_face], vals_per_face,
                        &state.values[static_cast<size_t>(m) * vals_per_face]);
        }
    }
    return state;
}

void
ImmersedFaceSet::restore_regrid_snapshot (const RegridSnapshot& state)
{
    const int nl = num_slab_layers();
    const int vals_per_face = 2 + nl;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state.num_slab_layers == nl && state.nx == m_cells_x &&
                                     state.ny == m_cells_y && state.nz == m_cells_z,
                                     "sim.ibebal: slab layers or level domain changed during regrid");
    const Long new_face_count = m_num_faces_dir[0] + m_num_faces_dir[1] + m_num_faces_dir[2];
    if (state.face_total == 0 || new_face_count == 0) {
        Print() << "[IBSEB] Level " << m_lev << " regrid: restored 0 of " << new_face_count
                << " faces; " << new_face_count << " new faces start at T_surface_init.\n";
        return;
    }
    const int nf = m_num_faces;
    const bool io = ParallelDescriptor::IOProcessor();
    const int root = ParallelDescriptor::IOProcessorNumber();
    std::vector<int> hi(nf), hj(nf), hk(nf), hd(nf), hs(nf);
    Gpu::copy(Gpu::deviceToHost, d_i.begin(), d_i.end(), hi.begin());
    Gpu::copy(Gpu::deviceToHost, d_j.begin(), d_j.end(), hj.begin());
    Gpu::copy(Gpu::deviceToHost, d_k.begin(), d_k.end(), hk.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_dir.begin(), d_face_dir.end(), hd.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_side.begin(), d_face_side.end(), hs.begin());
    Gpu::streamSynchronize();
    std::vector<Long> key(nf);
    for (int n = 0; n < nf; ++n) {
        key[n] = face_serial_id(hi[n] - m_domain_low[0], hj[n] - m_domain_low[1], hk[n] - m_domain_low[2],
                          hd[n], hs[n], m_cells_y, m_cells_z);
    }
    std::vector<int> counts, disp, scaled_counts, scaled_disp;
    tally_per_rank(nf, counts, disp);
    widen_counts(counts, disp, vals_per_face, scaled_counts, scaled_disp);
    Long total = 0;
    for (int c : counts) { total += c; }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total * vals_per_face < std::numeric_limits<int>::max(),
                                     "sim.ibebal: too many face records to transfer on regrid");
    std::vector<Long> gathered_serial_ids(io ? total : 0);
    ParallelDescriptor::Gatherv(key.data(), nf, gathered_serial_ids.data(), counts, disp, root);
    std::vector<double> gathered_records(io ? static_cast<size_t>(total) * vals_per_face : 0);
    Long restored = 0;
    if (io) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state.keys.size() == static_cast<size_t>(state.face_total) &&
                                         state.values.size() == static_cast<size_t>(state.face_total) * vals_per_face,
                                         "sim.ibebal: incomplete face state captured before regrid");
        for (Long m = 0; m < total; ++m) {
            double* r = &gathered_records[static_cast<size_t>(m) * vals_per_face];
            const auto it = std::lower_bound(state.keys.begin(), state.keys.end(), gathered_serial_ids[m]);
            if (it != state.keys.end() && *it == gathered_serial_ids[m]) {
                const size_t old = static_cast<size_t>(it - state.keys.begin());
                std::copy_n(&state.values[old * vals_per_face], vals_per_face, r);
                ++restored;
            } else {
                r[0] = m_ibebal_config.T_surface_init;
                r[1] = 0.0;
                for (int l = 0; l < nl; ++l) { r[2+l] = m_ibebal_config.T_surface_init; }
            }
        }
        Print() << "[IBSEB] Level " << m_lev << " regrid: restored " << restored << " of " << total
                << " faces; " << total - restored << " new faces start at T_surface_init.\n";
    }
    std::vector<double> val(static_cast<size_t>(nf) * vals_per_face);
#ifdef AMREX_USE_MPI
    BL_MPI_REQUIRE(Distribute_uneven(gathered_records.data(), scaled_counts.data(), scaled_disp.data(), MPI_DOUBLE,
                                val.data(), nf * vals_per_face, MPI_DOUBLE, root, ParallelDescriptor::Communicator()));
#else
    val = gathered_records;
#endif
    std::vector<Real> ht(nf), hh(nf), slab(static_cast<size_t>(nf) * nl);
    for (int n = 0; n < nf; ++n) {
        const double* r = &val[static_cast<size_t>(n) * vals_per_face];
        ht[n] = r[0]; hh[n] = r[1];
        for (int l = 0; l < nl; ++l) { slab[static_cast<size_t>(n) * nl + l] = r[2+l]; }
    }
    Gpu::copy(Gpu::hostToDevice, ht.begin(), ht.end(), d_skin_temp.begin());
    Gpu::copy(Gpu::hostToDevice, hh.begin(), hh.end(), d_H.begin());
    Gpu::copy(Gpu::hostToDevice, slab.begin(), slab.end(), d_slab_temp.begin());
    Gpu::streamSynchronize();
}

void
ImmersedFaceSet::report (Real time, int step, bool emit_csv) const
{
    std::vector<Real> h_T(m_num_faces), h_A(m_num_faces);
    std::vector<int>  h_b(m_num_faces);
    Gpu::copy(Gpu::deviceToHost, d_skin_temp.begin(), d_skin_temp.end(), h_T.begin());
    Gpu::copy(Gpu::deviceToHost, d_face_area.begin(),   d_face_area.end(),   h_A.begin());
    Gpu::copy(Gpu::deviceToHost, d_building_id.begin(),    d_building_id.end(),    h_b.begin());
    Gpu::streamSynchronize();

    std::vector<Real> h_S(m_num_faces), h_shadow(m_num_faces), h_L(m_num_faces), h_H(m_num_faces), h_G(m_num_faces), h_r(m_num_faces), h_Q(m_num_faces), h_w(m_num_faces);
    Gpu::copy(Gpu::deviceToHost, d_conv_velocity.begin(), d_conv_velocity.end(), h_w.begin());
    Gpu::copy(Gpu::deviceToHost, d_balance_error.begin(), d_balance_error.end(), h_r.begin());
    Gpu::copy(Gpu::deviceToHost, d_external_heat.begin(), d_external_heat.end(), h_Q.begin());
    Gpu::copy(Gpu::deviceToHost, d_solar_absorbed.begin(), d_solar_absorbed.end(), h_S.begin());
    Gpu::copy(Gpu::deviceToHost, d_shade_fraction.begin(), d_shade_fraction.end(), h_shadow.begin());
    Gpu::copy(Gpu::deviceToHost, d_longwave_net.begin(), d_longwave_net.end(), h_L.begin());
    Gpu::copy(Gpu::deviceToHost, d_H.begin(), d_H.end(), h_H.begin());
    Gpu::copy(Gpu::deviceToHost, d_G.begin(), d_G.end(), h_G.begin());
    Gpu::streamSynchronize();

    std::vector<Real> bsum(m_num_buildings + 1, 0.0), bsw(m_num_buildings + 1, 0.0), bsh(m_num_buildings + 1, 0.0), blw(m_num_buildings + 1, 0.0), bH(m_num_buildings + 1, 0.0);
    std::vector<Real> bG(m_num_buildings + 1, 0.0), bQ(m_num_buildings + 1, 0.0), bldg_skin_temp_min(m_num_buildings + 1, 1.0e30), bldg_skin_temp_max(m_num_buildings + 1, -1.0e30), bldg_residual_peak(m_num_buildings + 1, 0.0);
    Real tmin = 1.0e30, tmax = -1.0e30, sw_total = 0.0, sw_peak = 0.0, shadow_area = 0.0, lw_total = 0.0, sensible_flux_sum = 0.0, ground_flux_sum = 0.0;
    Real residual_peak = 0.0, ext_flux_sum = 0.0, w_star_peak = 0.0;
    for (int n = 0; n < m_num_faces; ++n) {
        w_star_peak = std::max(w_star_peak, h_w[n]);
        ground_flux_sum += h_G[n] * h_A[n];
        ext_flux_sum += h_Q[n] * h_A[n];
        residual_peak = std::max(residual_peak, h_r[n]);
        bG[h_b[n]]   += h_G[n] * h_A[n];
        bQ[h_b[n]]   += h_Q[n] * h_A[n];
        bldg_skin_temp_min[h_b[n]] = std::min(bldg_skin_temp_min[h_b[n]], h_T[n]);
        bldg_skin_temp_max[h_b[n]] = std::max(bldg_skin_temp_max[h_b[n]], h_T[n]);
        bldg_residual_peak[h_b[n]]  = std::max(bldg_residual_peak[h_b[n]], h_r[n]);
        bsum[h_b[n]] += h_T[n] * h_A[n];
        bsw[h_b[n]]  += h_S[n] * h_A[n];
        bsh[h_b[n]]  += h_shadow[n] * h_A[n];
        blw[h_b[n]]  += h_L[n] * h_A[n];
        bH[h_b[n]]   += h_H[n] * h_A[n];
        tmin = std::min(tmin, h_T[n]);
        tmax = std::max(tmax, h_T[n]);
        sw_total  += h_S[n] * h_A[n];
        sw_peak   = std::max(sw_peak, h_S[n]);
        shadow_area += h_shadow[n] * h_A[n];
        lw_total  += h_L[n] * h_A[n];
        sensible_flux_sum   += h_H[n] * h_A[n];
    }
    ParallelDescriptor::ReduceRealSum(bsum.data(), m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(bsw.data(),  m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(bsh.data(),  m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(blw.data(),  m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(bH.data(),   m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(bG.data(),   m_num_buildings + 1);
    ParallelDescriptor::ReduceRealSum(bQ.data(),   m_num_buildings + 1);
    ParallelDescriptor::ReduceRealMin(bldg_skin_temp_min.data(), m_num_buildings + 1);
    ParallelDescriptor::ReduceRealMax(bldg_skin_temp_max.data(), m_num_buildings + 1);
    ParallelDescriptor::ReduceRealMax(bldg_residual_peak.data(),  m_num_buildings + 1);
    ParallelDescriptor::ReduceRealMax(residual_peak);
    ParallelDescriptor::ReduceRealMax(w_star_peak);
    ParallelDescriptor::ReduceRealSum(ext_flux_sum);
    ParallelDescriptor::ReduceRealMin(tmin);
    ParallelDescriptor::ReduceRealMax(tmax);
    ParallelDescriptor::ReduceRealSum(sw_total);
    ParallelDescriptor::ReduceRealMax(sw_peak);
    ParallelDescriptor::ReduceRealSum(shadow_area);
    ParallelDescriptor::ReduceRealSum(lw_total);
    ParallelDescriptor::ReduceRealSum(sensible_flux_sum);
    ParallelDescriptor::ReduceRealSum(ground_flux_sum);
    const Real ground_flux_mean   = (m_total_area > 0.0) ? ground_flux_sum / m_total_area : 0.0;
    const Real sw_abs_avg  = (m_total_area > 0.0) ? sw_total / m_total_area : 0.0;
    const Real shadow_fraction  = (m_total_area > 0.0) ? shadow_area / m_total_area : 0.0;
    const Real lw_net_avg  = (m_total_area > 0.0) ? lw_total / m_total_area : 0.0;
    const Real sensible_flux_mean   = (m_total_area > 0.0) ? sensible_flux_sum / m_total_area : 0.0;

    const Long face_count_all = m_num_faces_dir[0] + m_num_faces_dir[1] + m_num_faces_dir[2];
    Print() << "[IBSEB] lev=" << m_lev << " step=" << step << " t=" << time
            << " faces=" << face_count_all
            << " (x=" << m_num_faces_dir[0] << " y=" << m_num_faces_dir[1] << " z=" << m_num_faces_dir[2] << ")"
            << " building_mask=" << m_num_buildings
            << " area=" << std::setprecision(10) << m_total_area << " m2"
            << " T_surface_min=" << ((face_count_all > 0) ? tmin : Real(0.0))
            << " T_surface_max=" << ((face_count_all > 0) ? tmax : Real(0.0))
            << " SW_abs_mean=" << sw_abs_avg << " SW_abs_max=" << sw_peak
            << " shadow_frac=" << shadow_fraction << " LW_net_mean=" << lw_net_avg
            << " sensible_flux_mean=" << sensible_flux_mean << " ground_flux_mean=" << ground_flux_mean
            << " Q_ext_mean=" << ((m_total_area > 0.0) ? ext_flux_sum / m_total_area : Real(0.0))
            << " resid_max=" << residual_peak
            << " w_star_max=" << w_star_peak
            << " H_total_W=" << std::setprecision(12) << sensible_flux_sum << "\n";
    {
        Real ms = (m_cost_samples > 0) ? 1000.0 * m_cost_seconds / m_cost_samples : 0.0;
        Real step_ms_peak = ms; int face_count_peak = m_num_faces;
        ParallelDescriptor::ReduceRealMax(step_ms_peak);
        ParallelDescriptor::ReduceIntMax(face_count_peak);
        Print() << "[IBSEB] cost: lev=" << m_lev << " advance_ms_per_step_max=" << std::setprecision(4) << step_ms_peak
                << " faces_per_rank_max=" << face_count_peak << " ranks=" << ParallelDescriptor::NProcs()
                << " init_s=" << m_init_cost_seconds << "\n";
    }

    if (m_ibebal_config.debug) {
        for (int b = 1; b <= m_num_buildings; ++b) {
            const Real bldg_skin_temp_avg = (m_building_area[b] > 0.0) ? bsum[b] / m_building_area[b] : Real(0.0);
            const Real swm = (m_building_area[b] > 0.0) ? bsw[b] / m_building_area[b] : Real(0.0);
            const Real shf = (m_building_area[b] > 0.0) ? bsh[b] / m_building_area[b] : Real(0.0);
            const Real lwm = (m_building_area[b] > 0.0) ? blw[b] / m_building_area[b] : Real(0.0);
            const Real Hm  = (m_building_area[b] > 0.0) ? bH[b]  / m_building_area[b] : Real(0.0);
            const Real Gm  = (m_building_area[b] > 0.0) ? bG[b]  / m_building_area[b] : Real(0.0);
            Print() << "[IBSEB DEBUG]   building " << b << ": faces=" << m_building_face_count[b]
                    << " area=" << m_building_area[b] << " m2 T_skin_mean=" << bldg_skin_temp_avg << " K"
                    << " [" << bldg_skin_temp_min[b] << ", " << bldg_skin_temp_max[b] << "]"
                    << " SW_abs_mean=" << swm << " W/m2 shadow_frac=" << shf
                    << " LW_net_mean=" << lwm << " W/m2 sensible_flux_mean=" << Hm << " W/m2 ground_flux_mean=" << Gm
                    << " W/m2 resid_max=" << bldg_residual_peak[b] << " W/m2\n";
        }
    }

    if (emit_csv && !m_ibebal_config.face_dump_prefix.empty()) {
        std::string prefix = m_ibebal_config.face_dump_prefix;
        if (m_lev > 0) { prefix += ".lev" + std::to_string(m_lev); }
        if (m_ibebal_config.face_dump_tag_step) {
            std::ostringstream os;
            os << prefix << ".step" << std::setw(6) << std::setfill('0') << step;
            prefix = os.str();
        }
        write_face_table(prefix);
    }

    if (!emit_csv || !ParallelDescriptor::IOProcessor()) { return; }
    const std::string header =
        "time_s,step,level,building,n_sfc_faces,area_m2,T_skin_mean_K,SW_abs_mean_Wm2,shadow_frac,LW_net_mean_Wm2,H_mean_Wm2,"
        "G_mean_Wm2,Q_ext_mean_Wm2,T_skin_min_K,T_skin_max_K,resid_max_Wm2,"
        "sun_zen_angle_deg,solar_azimuth_deg,dni_Wm2,diffuse_h_Wm2,root_building_index";
    bool csv_header_missing = true;
    {
        std::ifstream probe(m_ibebal_config.report_path);
        std::string first;
        if (probe.good() && std::getline(probe, first)) {
            if (!first.empty() && first.back() == '\r') { first.pop_back(); }
            if (first != header) {
                Abort("sim.ibebal: " + m_ibebal_config.report_path + " has another set of columns than this version writes ("
                      + first.substr(0, 60) + "...); move it aside or set sim.ibebal.report_path to a new name");
            }
            csv_header_missing = false;
        }
    }
    std::ofstream csv(m_ibebal_config.report_path, std::ios::app);
    if (csv_header_missing) { csv << header << "\n"; }
    for (int b = 1; b <= m_num_buildings; ++b) {
        const Real bldg_skin_temp_avg = (m_building_area[b] > 0.0) ? bsum[b] / m_building_area[b] : Real(0.0);
        const Real swm   = (m_building_area[b] > 0.0) ? bsw[b]  / m_building_area[b] : Real(0.0);
        const Real shf   = (m_building_area[b] > 0.0) ? bsh[b]  / m_building_area[b] : Real(0.0);
        const Real lwm   = (m_building_area[b] > 0.0) ? blw[b]  / m_building_area[b] : Real(0.0);
        const Real Hm    = (m_building_area[b] > 0.0) ? bH[b]   / m_building_area[b] : Real(0.0);
        const Real Gm    = (m_building_area[b] > 0.0) ? bG[b]   / m_building_area[b] : Real(0.0);
        const Real Qm    = (m_building_area[b] > 0.0) ? bQ[b]   / m_building_area[b] : Real(0.0);
        csv << std::setprecision(10) << time << "," << step << "," << m_lev << "," << b << ","
            << m_building_face_count[b] << "," << m_building_area[b] << "," << bldg_skin_temp_avg << "," << swm << "," << shf << "," << lwm << "," << Hm << ","
            << Gm << "," << Qm << "," << bldg_skin_temp_min[b] << "," << bldg_skin_temp_max[b] << "," << bldg_residual_peak[b] << ","
            << m_current_sun.zenith_angle * 180.0 / PI << "," << m_current_sun.sun_bearing * 180.0 / PI << "," << m_current_sun.dni << "," << m_current_sun.diffuse_horizontal << ","
            << m_to_root_building[b] << "\n";
    }
}
