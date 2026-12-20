#include <AtmSim_CanopyDrag.H>
#include <cmath>
#include <AtmSim_NumConst.H>
#include <AtmSim_ForestUtils.H>
#include <AtmSim_GridUtils.H>
#include <AMReX_Reduce.H>

using namespace amrex;

namespace atmsim_detail_ForestDrag {

constexpr int leafden_quadrature_points = 100;

Real
compute_leafden_normalization (const Real leaf_area_peak)
{
    const std::string error = atmsim_forest_utils::validate_leafmax(
        leaf_area_peak, "sim.canopy_laimax");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error.c_str());

    const Real inv_count = Real(1.0) / Real(leafden_quadrature_points);
    Real profile_total = Real(0.0);
    for (int kk = 0; kk < leafden_quadrature_points; ++kk) {
        const Real eta = Real(kk) * inv_count;
        const Real ratio = (Real(1.0) - leaf_area_peak) / (Real(1.0) - eta);
        if (eta < leaf_area_peak) {
            profile_total += amrex::Math::powi<6>(ratio) *
                           std::exp(Real(6.0) * (Real(1.0) - ratio));
        } else {
            profile_total += std::sqrt(ratio) *
                           std::exp(Real(0.5) * (Real(1.0) - ratio));
        }
    }

    const Real normalization = profile_total * inv_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(normalization) && normalization > Real(0.0),
        "Lalic--Mihailovic LAD normalization must be finite and positive");
    return normalization;
}

void
warn_source_grid_coverage (const MultiFab& sample_field,
                                            const Geometry& geom,
                                            Real src_xorig, Real src_yorig,
                                            Real grid_spacing_x, Real src_dy,
                                            int src_nx, int src_ny,
                                            int level)
{
    ReduceOps<ReduceOpSum, ReduceOpSum> reduce_op;
    ReduceData<Long, Long> reduce_data(reduce_op);
    const auto dx = geom.CellSizeArray();
    const auto prob_lo = geom.ProbLoArray();
    const int last_ix = src_nx - 1;
    const int last_iy = src_ny - 1;

    const int ten_m_level = geom.Domain().smallEnd(2);

    for (MFIter mfi(sample_field, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box box = mfi.tilebox();
        if (box.smallEnd(2) > ten_m_level || box.bigEnd(2) < ten_m_level) { continue; }
        box.setSmall(2, ten_m_level);
        box.setBig(2, ten_m_level);
        reduce_op.eval(box, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int  ) -> GpuTuple<Long, Long> {
                const Real x = prob_lo[0] + (static_cast<Real>(i) + Real(0.5)) * dx[0];
                const Real y = prob_lo[1] + (static_cast<Real>(j) + Real(0.5)) * dx[1];
                const auto x_bracket = atmsim_grid_utils::locate_uniform_cell(
                    x, src_xorig, grid_spacing_x, src_nx);
                const auto y_bracket = atmsim_grid_utils::locate_uniform_cell(
                    y, src_yorig, src_dy, src_ny);
                const Long outside = (x_bracket.inside && y_bracket.inside) ? Long(0) : Long(1);
                return {Long(1), outside};
            });
    }

    const auto local = reduce_data.value();
    Long tgt_total_cnt = amrex::get<0>(local);
    Long uncovered_count = amrex::get<1>(local);
    ParallelDescriptor::ReduceLongSum(tgt_total_cnt);
    ParallelDescriptor::ReduceLongSum(uncovered_count);
    if (ParallelDescriptor::IOProcessor() && uncovered_count > 0) {
        const Real src_xupper = src_xorig + static_cast<Real>(last_ix) * grid_spacing_x;
        const Real src_yupper = src_yorig + static_cast<Real>(last_iy) * src_dy;
        const Real tgt_xlow = geom.ProbLo(0) + Real(0.5) * geom.CellSize(0);
        const Real tgt_ylow = geom.ProbLo(1) + Real(0.5) * geom.CellSize(1);
        const Real tgt_xhigh = geom.ProbHi(0) - Real(0.5) * geom.CellSize(0);
        const Real tgt_yhigh = geom.ProbHi(1) - Real(0.5) * geom.CellSize(1);
        const Real percentage = tgt_total_cnt > 0
            ? Real(100.0) * static_cast<Real>(uncovered_count) /
              static_cast<Real>(tgt_total_cnt) : Real(0.0);
        Print() << "WARNING: Forest source grid does not cover ATMSIM target cell centers"
                << " at level " << level << ": outside " << uncovered_count << " of "
                << tgt_total_cnt << " (" << percentage << "%). Source extent x=["
                << src_xorig << ", " << src_xupper << "] y=[" << src_yorig << ", "
                << src_yupper << "]; target extent x=[" << tgt_xlow << ", "
                << tgt_xhigh << "] y=[" << tgt_ylow << ", " << tgt_yhigh << "].\n";
    }
}

}
using namespace atmsim_detail_ForestDrag;

CanopyDrag::CanopyDrag (std::string canopyfile)
{
    std::ifstream file(canopyfile, std::ios::in);
    if (!file.good()) {
        Abort("Cannot find forest file: " + canopyfile);
    }
    Real first_num, second_num, third_num, row_val4, col_diameter, col_coef, col_leafarea, col_leafmax;
    int record_index = 0;
    while (file >> first_num >> second_num >> third_num >> row_val4 >> col_diameter >> col_coef >>
           col_leafarea >> col_leafmax) {
        ++record_index;
        if (first_num == Real(2.0)) {
            const std::string error = atmsim_forest_utils::validate_leafmax(
                col_leafmax, "Forest file '" + canopyfile + "' row " +
                std::to_string(record_index) + " column 8 (leaf_area_peak)");
            if (!error.empty()) {
                Abort(error);
            }
        }
        m_type_canopy.push_back(first_num);
        m_x_canopy.push_back(second_num);
        m_y_canopy.push_back(third_num);
        m_height_canopy.push_back(row_val4);
        m_diameter_canopy.push_back(col_diameter);
        m_drag_coeff_canopy.push_back(col_coef);
        m_leaf_area_canopy.push_back(col_leafarea);
        m_leaf_area_peak_canopy.push_back(col_leafmax);
    }
    file.close();
}

CanopyDrag::CanopyDrag (std::string leaf_area_file,
                        std::string tree_height_file,
                        Real drag_coeff_const,
                        int tree_class,
                        Real leaf_area_peak)
{
    m_use_grid_data = true;
    m_use_const_drag_coeff     = true;
    m_drag_coeff_const         = drag_coeff_const;
    m_tree_class        = tree_class;
    m_leaf_area_peak           = leaf_area_peak;

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        tree_class == 1 || tree_class == 2,
        "canopy_tree_kind must be 1 or 2");
    if (tree_class == 2) {
        const std::string error = atmsim_forest_utils::validate_leafmax(
            leaf_area_peak, "sim.canopy_laimax");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error.c_str());
        m_leaf_area_norm = compute_leafden_normalization(leaf_area_peak);
    }

    amrex::ignore_unused(leaf_area_file, tree_height_file);
    Abort("ATMSIM must be compiled with ArrayFile support to use gridded forest data");
}

CanopyDrag::CanopyDrag (std::string leaf_area_file,
                        std::string tree_height_file,
                        std::string drag_coeff_file,
                        int tree_class,
                        Real leaf_area_peak)
{
    m_use_grid_data = true;
    m_tree_class = tree_class;
    m_leaf_area_peak = leaf_area_peak;

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        tree_class == 1 || tree_class == 2,
        "canopy_tree_kind must be 1 or 2");
    if (tree_class == 2) {
        const std::string error = atmsim_forest_utils::validate_leafmax(
            leaf_area_peak, "sim.canopy_laimax");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error.c_str());
        m_leaf_area_norm = compute_leafden_normalization(leaf_area_peak);
    }

    amrex::ignore_unused(leaf_area_file, tree_height_file, drag_coeff_file);
    Abort("ATMSIM must be compiled with ArrayFile support to use gridded forest data");
}

void
CanopyDrag::define_canopy_field (const BoxArray& ba,
                               const DistributionMapping& dm,
                               Geometry& geom,
                               MultiFab* z_phys_center,
                               MultiFab* z_phys_nd,
                               bool need_leaf_area_field,
                               int level)
{
    m_need_leaf_area_field = need_leaf_area_field;
    const auto& dx = geom.CellSizeArray();
    const auto& prob_lo = geom.ProbLoArray();

    bool all_boxes_at_bottom = true;
    for (int i = 0; i < ba.size(); i++) {
        if (ba[i].smallEnd(2) != geom.Domain().smallEnd(2)) {
            all_boxes_at_bottom = false;
        }
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(all_boxes_at_bottom,
        "Forest drag needs every box of the level to reach the ground: do not split the grids "
        "in z (amr.max_grid_size in z at least the number of cells in z), and refine forested "
        "levels from the ground up");

    m_canopy_drag.reset();
    m_canopy_drag = std::make_unique<MultiFab>(ba,dm,1,1);
    m_canopy_drag->setVal(zero);

    m_leaf_area_field.reset();
    if (m_need_leaf_area_field) {
        m_leaf_area_field = std::make_unique<MultiFab>(ba,dm,1,1);
        m_leaf_area_field->setVal(zero);
    }

    const Real zero_dev   = zero;
    const Real one_dev    = one;
    const Real half_dev = half_value;
    const Real quarter_d = fourth;
    const bool keep_projected_area = m_need_leaf_area_field;

    if (m_use_grid_data) {

        const Real* leafarea_data_h    = m_source_grid.leaf_area.data();
        const Real* canopy_data_h = m_source_grid.canopy_height.data();
        const Real* coef_data_h     = m_use_const_drag_coeff ? nullptr : m_source_grid.drag_coeff.data();

        const int src_nx   = m_source_grid.nx;
        const int src_ny   = m_source_grid.ny;
        const Real grid_spacing_x  = m_source_grid.dx;
        const Real src_dy  = m_source_grid.dy;
        const Real src_xorig = m_source_grid.x0;
        const Real src_yorig = m_source_grid.y0;

        warn_source_grid_coverage(
            *m_canopy_drag, geom, src_xorig, src_yorig, grid_spacing_x, src_dy,
            src_nx, src_ny, level);

        const int grid_size = m_source_grid.nx * m_source_grid.ny;
        Gpu::DeviceVector<Real> leafarea_data_d(grid_size);
        Gpu::DeviceVector<Real> canopy_data_d(grid_size);
        Gpu::DeviceVector<Real> coef_data_d;
        if (!m_use_const_drag_coeff) {
            coef_data_d.resize(grid_size);
        }

        Gpu::copy(Gpu::hostToDevice, leafarea_data_h, leafarea_data_h + grid_size,
                  leafarea_data_d.begin());
        Gpu::copy(Gpu::hostToDevice, canopy_data_h, canopy_data_h + grid_size,
                  canopy_data_d.begin());
        if (!m_use_const_drag_coeff) {
            Gpu::copy(Gpu::hostToDevice, coef_data_h, coef_data_h + grid_size,
                      coef_data_d.begin());
        }

        const Real* leafarea_data    = leafarea_data_d.data();
        const Real* canopy_data = canopy_data_d.data();
        const Real* coef_data     = m_use_const_drag_coeff ? nullptr : coef_data_d.data();
        const Real drag_coeff_const     = m_drag_coeff_const;
        const bool use_const_coef = m_use_const_drag_coeff;

        const int tree_class = m_tree_class;
        const Real leaf_area_peak   = m_leaf_area_peak;
        const Real leafden_normalization = m_leaf_area_norm;

        for (MFIter mfi(*m_canopy_drag); mfi.isValid(); ++mfi) {
            Box gtbx = mfi.growntilebox();
            const Array4<Real>& levelForcing   = m_canopy_drag->array(mfi);
            const Array4<Real> projectedArea = keep_projected_area
                ? m_leaf_area_field->array(mfi) : Array4<Real>{};
            const Array4<const Real>& z_cc_field  = z_phys_center->const_array(mfi);
            const Array4<const Real>& z_node_heights  = z_phys_nd->const_array(mfi);

            ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const Real x = prob_lo[0] + (i + half_dev) * dx[0];
                const Real y = prob_lo[1] + (j + half_dev) * dx[1];

                const Real z_sfc_val = quarter_d * (z_node_heights(i, j, 0) + z_node_heights(i + 1, j, 0) +
                                               z_node_heights(i, j + 1, 0) + z_node_heights(i + 1, j + 1, 0));
                const Real z = amrex::max((z_cc_field(i, j, k) - z_sfc_val), zero_dev);

                const auto x_bracket = atmsim_grid_utils::locate_uniform_cell(
                    x, src_xorig, grid_spacing_x, src_nx);
                const auto y_bracket = atmsim_grid_utils::locate_uniform_cell(
                    y, src_yorig, src_dy, src_ny);

                if (x_bracket.inside && y_bracket.inside) {
                    const int x_cell_lo = x_bracket.lower;
                    const int y_lo_idx = y_bracket.lower;
                    const Real wx = x_bracket.weight;
                    const Real wy = y_bracket.weight;

                    Real leafarea00 = leafarea_data[y_lo_idx * src_nx + x_cell_lo];
                    Real leafarea10 = leafarea_data[y_lo_idx * src_nx + (x_cell_lo + 1)];
                    Real leafarea01 = leafarea_data[(y_lo_idx + 1) * src_nx + x_cell_lo];
                    Real leafarea11 = leafarea_data[(y_lo_idx + 1) * src_nx + (x_cell_lo + 1)];
                    Real leafarea_interp = (leafarea00 * (one_dev - wx) + leafarea10 * wx) * (one_dev - wy) +
                                      (leafarea01 * (one_dev - wx) + leafarea11 * wx) * wy;

                    Real h00 = canopy_data[y_lo_idx * src_nx + x_cell_lo];
                    Real h10 = canopy_data[y_lo_idx * src_nx + (x_cell_lo + 1)];
                    Real h01 = canopy_data[(y_lo_idx + 1) * src_nx + x_cell_lo];
                    Real h11 = canopy_data[(y_lo_idx + 1) * src_nx + (x_cell_lo + 1)];
                    Real canopy_interp = (h00 * (one_dev - wx) + h10 * wx) * (one_dev - wy) +
                                         (h01 * (one_dev - wx) + h11 * wx) * wy;

                    Real coef_interp = drag_coeff_const;
                    if (!use_const_coef) {
                        Real coef00 = coef_data[y_lo_idx * src_nx + x_cell_lo];
                        Real coef10 = coef_data[y_lo_idx * src_nx + (x_cell_lo + 1)];
                        Real coef01 = coef_data[(y_lo_idx + 1) * src_nx + x_cell_lo];
                        Real coef11 = coef_data[(y_lo_idx + 1) * src_nx + (x_cell_lo + 1)];
                        coef_interp = (coef00 * (one_dev - wx) + coef10 * wx) * (one_dev - wy) +
                                    (coef01 * (one_dev - wx) + coef11 * wx) * wy;
                    }

                    if (z < canopy_interp && canopy_interp > zero_dev && leafarea_interp > zero_dev) {
                        Real af;
                        Real factor = one_dev;

                        if (tree_class == 1) {
                            af = leafarea_interp / canopy_interp;
                        } else {
                            const Real peakHeight = leaf_area_peak * canopy_interp;
                            af = leafarea_interp / (canopy_interp * leafden_normalization);

                            Real ratio = (canopy_interp - peakHeight) / (canopy_interp - z);
                            if (z < peakHeight) {
                                factor = amrex::Math::powi<6>(ratio) *
                                         std::exp(Real(6.0) * (one_dev - ratio));
                            } else {
                                factor = std::sqrt(ratio) *
                                         std::exp(half_dev * (one_dev - ratio));
                            }
                        }

                        levelForcing(i, j, k)   = coef_interp * af * factor;
                        if (keep_projected_area) {
                            projectedArea(i, j, k) = af * factor;
                        }
                    }
                }
            });
        }

        Gpu::synchronize();

    } else {

        for (unsigned ii = 0; ii < m_x_canopy.size(); ++ii) {
            Real af;
            Real peakHeight = zero_dev;
            int  tf      = int(m_type_canopy[ii]);
            Real hf      = m_height_canopy[ii];
            Real xf      = m_x_canopy[ii];
            Real yf      = m_y_canopy[ii];
            Real df      = m_diameter_canopy[ii];
            Real cdf     = m_drag_coeff_canopy[ii];
            Real treeLeafarea    = m_leaf_area_canopy[ii];
            Real treeLeafmax = m_leaf_area_peak_canopy[ii];

            if (tf == 1) {
                af = treeLeafarea / hf;
            } else {
                peakHeight = treeLeafmax * hf;
                af = treeLeafarea / (hf * compute_leafden_normalization(treeLeafmax));
            }

            for (MFIter mfi(*m_canopy_drag); mfi.isValid(); ++mfi) {
                Box gtbx = mfi.growntilebox();
                const Array4<Real>& levelForcing   = m_canopy_drag->array(mfi);
                const Array4<Real> projectedArea = keep_projected_area
                    ? m_leaf_area_field->array(mfi) : Array4<Real>{};
                const Array4<const Real>& z_cc_field  = z_phys_center->const_array(mfi);
                const Array4<const Real>& z_node_heights  = z_phys_nd->const_array(mfi);

                ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    const Real x = prob_lo[0] + (i + half_dev) * dx[0];
                    const Real y = prob_lo[1] + (j + half_dev) * dx[1];

                    const Real z_sfc_val = quarter_d * (z_node_heights(i,j  ,0) + z_node_heights(i+1,j  ,0)
                                              + z_node_heights(i,j+1,0) + z_node_heights(i+1,j+1,0));
                    const Real z = std::max((z_cc_field(i,j,k)-z_sfc_val), amrex::Real(0));

                    const Real radius = std::sqrt((x - xf) * (x - xf) +
                                                  (y - yf) * (y - yf));

                    Real factor = one_dev;
                    if ((z < hf) && (radius <= (half_dev * df))) {
                        if (tf == 2) {
                            Real ratio = (hf - peakHeight) / (hf - z);
                            if (z < peakHeight) {
                                factor = amrex::Math::powi<6>(ratio) *
                                         std::exp(Real(6.0) * (one_dev - ratio));
                            } else {
                                factor = std::sqrt(ratio) *
                                         std::exp(half_dev * (one_dev - ratio));
                            }
                        }
                        levelForcing(i, j, k) += cdf * af * factor;
                        if (keep_projected_area) {
                            projectedArea(i, j, k) += af * factor;
                        }
                    }
                });
            }
        }

    }

    m_canopy_drag->FillBoundary(geom.periodicity());
    if (m_leaf_area_field != nullptr) {
        m_leaf_area_field->FillBoundary(geom.periodicity());
    }

}

