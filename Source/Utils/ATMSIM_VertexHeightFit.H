#ifndef ATMSIM_VERTEX_HEIGHT_FIT_H_
#define ATMSIM_VERTEX_HEIGHT_FIT_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "AMReX.H"
#include "AMReX_Array4.H"
#include "AMReX_BLassert.H"
#include "AMReX_Box.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_GpuDevice.H"
#include "AMReX_Geometry.H"
#include "AMReX_MultiFab.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"

#include "ATMSIM_TerrainReconstruction.H"
#include "AtmSim_NumConst.H"

enum class SmoothnessOperator
{
    GradientOp,
    Laplacian
};

struct FitInfo {
    int  iterations           = 0;
    amrex::Real last_residual = zero;
    bool converged            = false;
    int  damping_retries          = 0;
    amrex::Real applied_damping = zero;

    amrex::Real deviation            = zero;
    amrex::Real deviation_limit        = zero;
    amrex::Real max_average_mismatch    = zero;
    amrex::Real direct_fit_error = zero;
    amrex::Real min_value            = zero;
    amrex::Real max_value            = zero;

    int  n_grid_nodes              = 0;
    int  n_limited            = 0;
    amrex::Real max_clamp_change      = zero;
    int  extrema_count            = 0;
    amrex::Real max_extremum_excess   = zero;
};

class VertexHeightFit
{
public:
    using Real = amrex::Real;

    explicit VertexHeightFit (amrex::Box const& z_face_slice_box,
                                  amrex::Geometry const& geom)
        : m_z_face_slice_box(z_face_slice_box),
          m_i_lo(z_face_slice_box.smallEnd(0)),
          m_i_hi(z_face_slice_box.bigEnd(0)),
          m_j_lo(z_face_slice_box.smallEnd(1)),
          m_j_hi(z_face_slice_box.bigEnd(1))
    {
        if (!z_face_slice_box.ok()) {
            amrex::Abort("VertexHeightFit: z_face_slice_box is empty; the input "
                         "heights were probably never read.");
        }
        if (z_face_slice_box.length(2) != 1) {
            amrex::Abort("VertexHeightFit: z_face_slice_box must contain exactly one z cell.");
        }
        if (z_face_slice_box.smallEnd(2) != 0) {
            amrex::Abort("VertexHeightFit: z_face_slice_box must be a slab at k = 0; "
                         "all fabs are indexed at k = 0.");
        }

        m_vertex_box = amrex::surroundingNodes(z_face_slice_box);
        m_vertex_box.setSmall(2, 0);
        m_vertex_box.setBig(2, 0);

        m_x_diff_box = m_vertex_box; m_x_diff_box.growHi(0,-1);
        m_y_diff_box = m_vertex_box; m_y_diff_box.growHi(1,-1);
        m_interior_vertex_box = m_vertex_box;
        m_interior_vertex_box.grow(0,-1);
        m_interior_vertex_box.grow(1,-1);

        Real const dx = geom.CellSizeArray()[0];
        Real const dy = geom.CellSizeArray()[1];
        if (!(dx > zero) || !(dy > zero)) {
            amrex::Abort("VertexHeightFit: cell sizes must be positive.");
        }

        Real const h = std::min(dx,dy);
        m_x_scale  = h / dx;
        m_y_scale  = h / dy;
        m_x_scale_sq = m_x_scale * m_x_scale;
        m_y_scale_sq = m_y_scale * m_y_scale;
    }

    [[nodiscard]] amrex::Box const& vertexBox () const noexcept {
        return m_vertex_box;
    }

    [[nodiscard]] amrex::FArrayBox makeBaselineField (amrex::FArrayBox const& T) const
    {
        amrex::FArrayBox R(m_vertex_box,1,amrex::The_Managed_Arena());
        auto const temp_arr = T.const_array();
        auto const nodal_val_arr = R.array();

        for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
            int const jm = std::max(m_j_lo, std::min(j-1, m_j_hi));
            int const jp = std::max(m_j_lo, std::min(j  , m_j_hi));
            for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                int const im = std::max(m_i_lo, std::min(i-1, m_i_hi));
                int const ip = std::max(m_i_lo, std::min(i  , m_i_hi));
                nodal_val_arr(i,j,0) = fourth * ( temp_arr(im,jm,0) + temp_arr(ip,jm,0)
                                        + temp_arr(im,jp,0) + temp_arr(ip,jp,0) );
            }
        }
        return R;
    }

    [[nodiscard]] std::pair<amrex::FArrayBox,FitInfo>
    solve (amrex::FArrayBox const& T,
           amrex::FArrayBox const& reference,
           SmoothnessOperator smooth_op,
           Real residual_tolerance  = Real(1.e-10),
           Real smoothing           = Real(1.e-2),
           Real min_damping  = Real(2.5e-4),
           int  max_iterations      = 1000)
    {
        if (!(smoothing > zero)) {
            amrex::Abort("VertexHeightFit: smoothing weight must be positive.");
        }
        if (!(min_damping > zero)) {
            amrex::Abort("VertexHeightFit: applied_damping must be positive.");
        }

        m_smooth_op = smooth_op;
        m_smoothing = smoothing;

        m_face_scratch.resize(m_z_face_slice_box ,1,amrex::The_Managed_Arena());
        m_vertex_scratch.resize(m_vertex_box,1,amrex::The_Managed_Arena());
        m_x_diff.resize(m_x_diff_box,1,amrex::The_Managed_Arena());
        m_y_diff.resize(m_y_diff_box,1,amrex::The_Managed_Arena());
        if (m_interior_vertex_box.ok()) {
            m_curv.resize(m_interior_vertex_box,1,amrex::The_Managed_Arena());
        }

        FitInfo info;

        amrex::FArrayBox cell_mismatch(m_z_face_slice_box,1,amrex::The_Managed_Arena());
        Real mismatch_max = zero;
        Real temp_min      =  std::numeric_limits<Real>::max();
        Real t_exit_top      = -std::numeric_limits<Real>::max();
        {
            applyAverage(reference,cell_mismatch);
            auto const temp_arr = T.const_array();
            auto const field_view_arr = cell_mismatch.array();
            for (int j=m_j_lo; j<=m_j_hi; ++j) {
                for (int i=m_i_lo; i<=m_i_hi; ++i) {
                    field_view_arr(i,j,0) = temp_arr(i,j,0) - field_view_arr(i,j,0);
                    mismatch_max = std::max(mismatch_max, std::abs(field_view_arr(i,j,0)));
                    temp_min      = std::min(temp_min, temp_arr(i,j,0));
                    t_exit_top      = std::max(t_exit_top, temp_arr(i,j,0));
                }
            }
        }
        info.direct_fit_error = mismatch_max;
        info.deviation_limit = std::min(deviation_scale * mismatch_max,
                                      range_scale * (t_exit_top - temp_min));

        amrex::FArrayBox rhs(m_vertex_box,1,amrex::The_Managed_Arena());
        applyAverageAdj(cell_mismatch,rhs);

        amrex::FArrayBox E(m_vertex_box,1,amrex::The_Managed_Arena());
        amrex::FArrayBox S(m_vertex_box,1,amrex::The_Managed_Arena());

        m_damping = min_damping;
        bool accepted = false;
        for (int attempt=0; attempt<max_damping_tries; ++attempt) {
            FitInfo attempt_stats = runIterativeSolve(rhs,E,residual_tolerance,max_iterations);
            info.iterations += attempt_stats.iterations;
            info.last_residual = attempt_stats.last_residual;
            info.converged      = attempt_stats.converged;

            info.deviation = maxMagnitude(E);
            if (info.deviation <= info.deviation_limit) { accepted = true; break; }

            m_damping *= damping_growth;
            ++info.damping_retries;
        }

        if (accepted) {
            auto const cons_state_arr = S.array();
            auto const rho_const_view = reference.const_array();
            auto const excess_arr = E.const_array();
            for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
                for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                    cons_state_arr(i,j,0) = rho_const_view(i,j,0) + excess_arr(i,j,0);
                }
            }
        } else {
            S.copy<amrex::RunOn::Host>(reference,0,0,1);
            info.deviation = zero;
        }
        info.applied_damping = m_damping;

        fillDiagnostics(T,S,info);
        return {std::move(S),info};
    }

    [[nodiscard]] Real maxAverageMismatch (amrex::FArrayBox const& T,
                                        amrex::FArrayBox const& S) const
    {
        auto const temp_arr = T.const_array();
        auto const cons_state_arr = S.const_array();
        Real err = zero;
        for (int j=m_j_lo; j<=m_j_hi; ++j) {
            for (int i=m_i_lo; i<=m_i_hi; ++i) {
                Real const avg = fourth * ( cons_state_arr(i  ,j  ,0) + cons_state_arr(i+1,j  ,0)
                                          + cons_state_arr(i  ,j+1,0) + cons_state_arr(i+1,j+1,0) );
                err = std::max(err, std::abs(avg - temp_arr(i,j,0)));
            }
        }
        return err;
    }

    [[nodiscard]] Real roughnessEnergy (amrex::FArrayBox const& S) const
    {
        auto const cons_state_arr = S.const_array();
        Real value = zero;

        for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
            for (int i=m_i_lo; i<=m_i_hi; ++i) {
                Real const d = cons_state_arr(i+1,j,0) - cons_state_arr(i,j,0);
                value += d*d;
            }
        }
        for (int j=m_j_lo; j<=m_j_hi; ++j) {
            for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                Real const d = cons_state_arr(i,j+1,0) - cons_state_arr(i,j,0);
                value += d*d;
            }
        }
        return value;
    }

private:
    static constexpr amrex::Real deviation_scale = amrex::Real(2.0);
    static constexpr amrex::Real range_scale    = amrex::Real(0.25);
    static constexpr amrex::Real damping_growth        = amrex::Real(4.0);
    static constexpr int         max_damping_tries     = 24;

    amrex::Box m_z_face_slice_box;
    amrex::Box m_vertex_box;
    amrex::Box m_x_diff_box;
    amrex::Box m_y_diff_box;
    amrex::Box m_interior_vertex_box;
    int m_i_lo=0;
    int m_i_hi=-1;
    int m_j_lo=0;
    int m_j_hi=-1;
    amrex::Real m_x_scale  = one;
    amrex::Real m_y_scale  = one;
    amrex::Real m_x_scale_sq = one;
    amrex::Real m_y_scale_sq = one;
    amrex::Real m_smoothing = zero;
    amrex::Real m_damping     = zero;
    SmoothnessOperator m_smooth_op = SmoothnessOperator::GradientOp;

    mutable amrex::FArrayBox m_face_scratch;
    mutable amrex::FArrayBox m_vertex_scratch;
    mutable amrex::FArrayBox m_x_diff;
    mutable amrex::FArrayBox m_y_diff;
    mutable amrex::FArrayBox m_curv;

    void applyAverage (amrex::FArrayBox const& S,
                 amrex::FArrayBox& T) const
    {
        auto const cons_state_arr = S.const_array();
        auto const temp_arr = T.array();
        for (int j=m_j_lo; j<=m_j_hi; ++j) {
            for (int i=m_i_lo; i<=m_i_hi; ++i) {
                temp_arr(i,j,0) = fourth * ( cons_state_arr(i  ,j  ,0) + cons_state_arr(i+1,j  ,0)
                                        + cons_state_arr(i  ,j+1,0) + cons_state_arr(i+1,j+1,0) );
            }
        }
    }

    void applyAverageAdj (amrex::FArrayBox const& T,
                  amrex::FArrayBox& R) const
    {
        R.setVal<amrex::RunOn::Host>(zero);
        auto const temp_arr = T.const_array();
        auto const nodal_val_arr = R.array();
        for (int j=m_j_lo; j<=m_j_hi; ++j) {
            for (int i=m_i_lo; i<=m_i_hi; ++i) {
                Real const q = fourth * temp_arr(i,j,0);
                nodal_val_arr(i  ,j  ,0) += q;
                nodal_val_arr(i+1,j  ,0) += q;
                nodal_val_arr(i  ,j+1,0) += q;
                nodal_val_arr(i+1,j+1,0) += q;
            }
        }
    }

    void applyDiff (amrex::FArrayBox const& S,
                 amrex::FArrayBox& x_diff,
                 amrex::FArrayBox& y_diff) const
    {
        x_diff.setVal<amrex::RunOn::Host>(zero);
        y_diff.setVal<amrex::RunOn::Host>(zero);

        auto const cons_state_arr    = S.const_array();
        auto const x_diff_arr = x_diff.array();
        auto const y_diff_arr = y_diff.array();

        for (int j = m_j_lo; j <= m_j_hi + 1; ++j) {
            for (int i = m_i_lo; i <= m_i_hi; ++i) {
                x_diff_arr(i, j, 0) = m_x_scale * ( cons_state_arr(i+1, j, 0) - cons_state_arr(i, j, 0) );
            }
        }

        for (int j = m_j_lo; j <= m_j_hi; ++j) {
            for (int i = m_i_lo; i <= m_i_hi + 1; ++i) {
                y_diff_arr(i, j, 0) = m_y_scale * ( cons_state_arr(i, j+1, 0) - cons_state_arr(i, j, 0) );
            }
        }
    }

    void applyDiffAdj (amrex::FArrayBox const& x_diff,
                  amrex::FArrayBox const& y_diff,
                  amrex::FArrayBox& R) const
    {
        R.setVal<amrex::RunOn::Host>(zero);

        auto const x_flux_arr = x_diff.const_array();
        auto const y_flux_arr = y_diff.const_array();
        auto const nodal_val_arr  = R.array();

        for (int j = m_j_lo; j <= m_j_hi + 1; ++j) {
            for (int i = m_i_lo; i <= m_i_hi; ++i) {
                nodal_val_arr(i  , j, 0) -= m_x_scale * x_flux_arr(i, j, 0);
                nodal_val_arr(i+1, j, 0) += m_x_scale * x_flux_arr(i, j, 0);
            }
        }

        for (int j = m_j_lo; j <= m_j_hi; ++j) {
            for (int i = m_i_lo; i <= m_i_hi + 1; ++i) {
                nodal_val_arr(i, j  , 0) -= m_y_scale * y_flux_arr(i, j, 0);
                nodal_val_arr(i, j+1, 0) += m_y_scale * y_flux_arr(i, j, 0);
            }
        }
    }

    void applyDiffGram (amrex::FArrayBox const& S,
                   amrex::FArrayBox& R) const
    {
        applyDiff(S, m_x_diff, m_y_diff);
        applyDiffAdj(m_x_diff, m_y_diff, R);
    }

    void applyCurv (amrex::FArrayBox const& S,
                 amrex::FArrayBox& lap) const
    {
        lap.setVal<amrex::RunOn::Host>(zero);

        auto const cons_state_arr   = S.const_array();
        auto const curv_arr = lap.array();

        for (int j = m_j_lo + 1; j <= m_j_hi; ++j) {
            for (int i = m_i_lo + 1; i <= m_i_hi; ++i) {
                curv_arr(i, j, 0) = m_x_scale_sq * (         cons_state_arr(i+1, j  , 0)
                                            - two *  cons_state_arr(i  , j  , 0)
                                                   + cons_state_arr(i-1, j  , 0) )
                                 + m_y_scale_sq * (         cons_state_arr(i  , j+1, 0)
                                            - two *  cons_state_arr(i  , j  , 0)
                                                   + cons_state_arr(i  , j-1, 0) );
            }
        }
    }

    void applyCurvAdj (amrex::FArrayBox const& lap,
                  amrex::FArrayBox& R) const
    {
        R.setVal<amrex::RunOn::Host>(zero);

        auto const moisture_arr = lap.const_array();
        auto const nodal_val_arr = R.array();

        for (int j = m_j_lo + 1; j <= m_j_hi; ++j) {
            for (int i = m_i_lo + 1; i <= m_i_hi; ++i) {
                const amrex::Real val = moisture_arr(i, j, 0);
                nodal_val_arr(i-1, j  , 0) += m_x_scale_sq * val;
                nodal_val_arr(i+1, j  , 0) += m_x_scale_sq * val;
                nodal_val_arr(i  , j-1, 0) += m_y_scale_sq * val;
                nodal_val_arr(i  , j+1, 0) += m_y_scale_sq * val;
                nodal_val_arr(i  , j  , 0) -= two * (m_x_scale_sq + m_y_scale_sq) * val;
            }
        }
    }

    void applyCurvGram (amrex::FArrayBox const& S,
                   amrex::FArrayBox& R) const
    {
        if (!m_interior_vertex_box.ok()) {
            R.setVal<amrex::RunOn::Host>(zero);
            return;
        }
        applyCurv(S, m_curv);
        applyCurvAdj(m_curv, R);
    }

    void applySmoothnessOp (amrex::FArrayBox const& S,
                                 amrex::FArrayBox& R) const
    {
        switch (m_smooth_op) {
        case SmoothnessOperator::GradientOp:
            applyDiffGram(S, R);
            break;

        case SmoothnessOperator::Laplacian:
            applyCurvGram(S, R);
            break;

        default:
            amrex::Abort("VertexHeightFit: unsupported variation operator.");
        }
    }

    void applyNormalOp (amrex::FArrayBox const& S,
                 amrex::FArrayBox& R) const
    {
        applyAverage(S,m_face_scratch);
        applyAverageAdj(m_face_scratch,R);
        applySmoothnessOp(S,m_vertex_scratch);

        auto const nodal_val_arr = R.array();
        auto const v_comp_view = m_vertex_scratch.const_array();
        auto const cons_state_arr = S.const_array();
        for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
            for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                nodal_val_arr(i,j,0) += m_smoothing * v_comp_view(i,j,0) + m_damping * cons_state_arr(i,j,0);
            }
        }
    }

    void fillDiagonal (amrex::FArrayBox& diag) const
    {
        diag.setVal<amrex::RunOn::Host>(m_damping);
        auto const field_arr = diag.array();

        Real const qa = fourth * fourth;
        for (int j=m_j_lo; j<=m_j_hi; ++j) {
            for (int i=m_i_lo; i<=m_i_hi; ++i) {
                field_arr(i  ,j  ,0) += qa;
                field_arr(i+1,j  ,0) += qa;
                field_arr(i  ,j+1,0) += qa;
                field_arr(i+1,j+1,0) += qa;
            }
        }

        if (m_smooth_op == SmoothnessOperator::GradientOp) {
            Real const qx = m_smoothing * m_x_scale * m_x_scale;
            Real const qy = m_smoothing * m_y_scale * m_y_scale;
            for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
                for (int i=m_i_lo; i<=m_i_hi; ++i) {
                    field_arr(i  ,j,0) += qx;
                    field_arr(i+1,j,0) += qx;
                }
            }
            for (int j=m_j_lo; j<=m_j_hi; ++j) {
                for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                    field_arr(i,j  ,0) += qy;
                    field_arr(i,j+1,0) += qy;
                }
            }
        } else {
            Real const qx = m_smoothing * m_x_scale_sq * m_x_scale_sq;
            Real const qy = m_smoothing * m_y_scale_sq * m_y_scale_sq;
            Real const qc = m_smoothing * four * (m_x_scale_sq + m_y_scale_sq) * (m_x_scale_sq + m_y_scale_sq);
            for (int j=m_j_lo+1; j<=m_j_hi; ++j) {
                for (int i=m_i_lo+1; i<=m_i_hi; ++i) {
                    field_arr(i-1,j  ,0) += qx;
                    field_arr(i+1,j  ,0) += qx;
                    field_arr(i  ,j-1,0) += qy;
                    field_arr(i  ,j+1,0) += qy;
                    field_arr(i  ,j  ,0) += qc;
                }
            }
        }
    }

    void fillDiagnostics (amrex::FArrayBox const& T,
                             amrex::FArrayBox const& S,
                             FitInfo& info) const
    {
        auto const cons_state_arr = S.const_array();
        Real smin =  std::numeric_limits<Real>::max();
        Real smax = -std::numeric_limits<Real>::max();
        for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
            for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                smin = std::min(smin, cons_state_arr(i,j,0));
                smax = std::max(smax, cons_state_arr(i,j,0));
            }
        }
        info.min_value = smin;
        info.max_value = smax;
        info.max_average_mismatch = maxAverageMismatch(T,S);
    }

    [[nodiscard]] Real maxMagnitude (amrex::FArrayBox const& F) const
    {
        auto const sample_arr = F.const_array();
        Real v = zero;
        for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
            for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                v = std::max(v, std::abs(sample_arr(i,j,0)));
            }
        }
        return v;
    }

    [[nodiscard]] FitInfo runIterativeSolve (amrex::FArrayBox const& rhs,
                                               amrex::FArrayBox& x,
                                               Real residual_tolerance,
                                               int max_iterations) const
    {
        amrex::FArrayBox diag(m_vertex_box,1,amrex::The_Managed_Arena());
        fillDiagonal(diag);

        amrex::FArrayBox r (m_vertex_box,1,amrex::The_Managed_Arena());
        amrex::FArrayBox z (m_vertex_box,1,amrex::The_Managed_Arena());
        amrex::FArrayBox p (m_vertex_box,1,amrex::The_Managed_Arena());
        amrex::FArrayBox Mp(m_vertex_box,1,amrex::The_Managed_Arena());

        x.setVal<amrex::RunOn::Host>(zero);
        r.copy<amrex::RunOn::Host>(rhs,0,0,1);
        applyDiagPrecond(diag,r,z);
        p.copy<amrex::RunOn::Host>(z,0,0,1);

        Real rz = dot(r,z);
        Real const initial = std::sqrt(dot(r,r));
        Real const tol = residual_tolerance * std::max({initial,one});

        FitInfo info;
        info.last_residual = initial;
        if (initial <= tol) {
            info.converged = true;
            return info;
        }

        for (int it=0; it<max_iterations; ++it) {
            applyNormalOp(p,Mp);
            Real const pMp = dot(p,Mp);
            if (!(pMp > zero) || !std::isfinite(pMp)) {
                amrex::Abort("VertexHeightFit: CG curvature failure.");
            }

            Real const alpha = rz/pMp;
            {
                auto const map_x_arr  = x.array();
                auto const rho_const_view  = r.array();
                auto const scalar_view_arr  = p.const_array();
                auto const applied_arr = Mp.const_array();
                for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
                    for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                        map_x_arr(i,j,0) += alpha * scalar_view_arr(i,j,0);
                        rho_const_view(i,j,0) -= alpha * applied_arr(i,j,0);
                    }
                }
            }

            info.iterations = it+1;
            info.last_residual = std::sqrt(dot(r,r));
            if (info.last_residual <= tol) {
                info.converged = true;
                return info;
            }

            applyDiagPrecond(diag,r,z);
            Real const rz_new = dot(r,z);
            Real const beta = rz_new/rz;
            {
                auto const scalar_view_arr = p.array();
                auto const z_field_view = z.const_array();
                for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
                    for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                        scalar_view_arr(i,j,0) = z_field_view(i,j,0) + beta * scalar_view_arr(i,j,0);
                    }
                }
            }
            rz = rz_new;
        }
        return info;
    }

    void applyDiagPrecond (amrex::FArrayBox const& diag,
                      amrex::FArrayBox const& r,
                      amrex::FArrayBox& z) const
    {
        auto const field_arr = diag.const_array();
        auto const rho_const_view = r.const_array();
        auto const z_field_view = z.array();
        for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
            for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                z_field_view(i,j,0) = rho_const_view(i,j,0) / field_arr(i,j,0);
            }
        }
    }

    [[nodiscard]] Real dot (amrex::FArrayBox const& a,
                            amrex::FArrayBox const& b) const
    {
        auto const area_arr = a.const_array();
        auto const base_view_arr = b.const_array();
        Real v = zero;
        for (int j=m_j_lo; j<=m_j_hi+1; ++j) {
            for (int i=m_i_lo; i<=m_i_hi+1; ++i) {
                v += area_arr(i,j,0) * base_view_arr(i,j,0);
            }
        }
        return v;
    }
};

inline void
invert_average_line (amrex::Real const* t, int n, amrex::Real* s)
{
    using amrex::Real;

    s[0] = zero;
    for (int k(0); k<n; ++k) { s[k+1] = two*t[k] - s[k]; }

    Real acc(zero), sgn(one);
    for (int k(0); k<n; ++k) { acc += sgn * (s[k+1] - s[k]); sgn = -sgn; }
    Real const s0 = acc / (two * static_cast<Real>(n));

    sgn = one;
    for (int k(0); k<=n; ++k) { s[k] += sgn * s0; sgn = -sgn; }
}

inline std::pair<amrex::FArrayBox,FitInfo>
invert_average_slice (amrex::Box const& w_face_region,
                       amrex::FArrayBox const& z_face_height,
                       amrex::FArrayBox const& wall_ref_height)
{
    using amrex::Real;

    amrex::Box vertex_box = amrex::surroundingNodes(w_face_region);
    vertex_box.setSmall(2,0);
    vertex_box.setBig(2,0);

    amrex::FArrayBox S(vertex_box, 1, amrex::The_Managed_Arena());

    int const ilo = w_face_region.smallEnd(0), ihi = w_face_region.bigEnd(0);
    int const jlo = w_face_region.smallEnd(1), jhi = w_face_region.bigEnd(1);
    int const nx  = ihi - ilo + 1;
    int const ny  = jhi - jlo + 1;

    auto const temp_arr = z_face_height.const_array();
    auto const nodal_val_arr = wall_ref_height.const_array();
    auto const cons_state_arr = S.array();

    std::vector<Real> U(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny+1));
    std::vector<Real> target_line(static_cast<std::size_t>(std::max(nx,ny)));
    std::vector<Real> solved_line(static_cast<std::size_t>(std::max(nx,ny)+1));

    for (int i(0); i<nx; ++i) {
        for (int j(0); j<ny; ++j) { target_line[static_cast<std::size_t>(j)] = temp_arr(ilo+i,jlo+j,0); }
        invert_average_line(target_line.data(), ny, solved_line.data());
        for (int j(0); j<=ny; ++j) {
            U[static_cast<std::size_t>(i)*static_cast<std::size_t>(ny+1) +
              static_cast<std::size_t>(j)] = solved_line[static_cast<std::size_t>(j)];
        }
    }

    for (int j(0); j<=ny; ++j) {
        for (int i(0); i<nx; ++i) {
            target_line[static_cast<std::size_t>(i)] =
                U[static_cast<std::size_t>(i)*static_cast<std::size_t>(ny+1) +
                  static_cast<std::size_t>(j)];
        }
        invert_average_line(target_line.data(), nx, solved_line.data());
        for (int i(0); i<=nx; ++i) { cons_state_arr(ilo+i,jlo+j,0) = solved_line[static_cast<std::size_t>(i)]; }
    }

    FitInfo info;
    info.converged      = true;
    info.iterations     = 0;
    info.damping_retries    = 0;
    info.applied_damping = zero;
    info.deviation_limit  = zero;
    info.min_value      =  std::numeric_limits<Real>::max();
    info.max_value      = -std::numeric_limits<Real>::max();

    for (int j(jlo); j<=jhi+1; ++j) {
        for (int i(ilo); i<=ihi+1; ++i) {
            Real const v = cons_state_arr(i,j,0);
            info.min_value = std::min(info.min_value, v);
            info.max_value = std::max(info.max_value, v);
            info.deviation = std::max(info.deviation, std::abs(v - nodal_val_arr(i,j,0)));
        }
    }
    for (int j(jlo); j<=jhi; ++j) {
        for (int i(ilo); i<=ihi; ++i) {
            Real const a4 = fourth * ( cons_state_arr(i,j,0) + cons_state_arr(i+1,j,0)
                                     + cons_state_arr(i,j+1,0) + cons_state_arr(i+1,j+1,0) );
            Real const r4 = fourth * ( nodal_val_arr(i,j,0) + nodal_val_arr(i+1,j,0)
                                     + nodal_val_arr(i,j+1,0) + nodal_val_arr(i+1,j+1,0) );
            info.max_average_mismatch    = std::max(info.max_average_mismatch,
                                                 std::abs(a4 - temp_arr(i,j,0)));
            info.direct_fit_error = std::max(info.direct_fit_error,
                                                 std::abs(r4 - temp_arr(i,j,0)));
        }
    }
    info.last_residual = info.max_average_mismatch;

    return {std::move(S), info};
}

inline amrex::Real
limited_quartic_iface (amrex::Real const* a) noexcept
{
    using amrex::Real;

    Real const s  = ( Real(7.0) * (a[2] + a[3]) - (a[1] + a[4]) ) / Real(12.0);
    Real const lo = std::min(a[2], a[3]);
    Real const hi = std::max(a[2], a[3]);
    if (s >= lo && s <= hi) { return s; }

    Real const d2s = Real(3.0) * (a[2] - Real(2.0) * s + a[3]);
    bool sign_agrees = true;
    Real curv_min = std::numeric_limits<Real>::max();
    Real curv_max = zero;
    for (int k(1); k<=4; ++k) {
        Real const d2 = a[k-1] - Real(2.0) * a[k] + a[k+1];
        sign_agrees = sign_agrees && (d2 * d2s > zero);
        curv_min = std::min(curv_min, std::abs(d2));
        curv_max = std::max(curv_max, std::abs(d2));
    }
    if (sign_agrees && curv_max <= Real(1.5) * curv_min) {
        Real const curv_cap = std::min(Real(1.25) * curv_min, std::abs(d2s));
        return Real(0.5) * (a[2] + a[3]) - std::copysign(curv_cap, d2s) / Real(6.0);
    }
    return std::min(std::max(s, lo), hi);
}

inline std::pair<amrex::FArrayBox,FitInfo>
limited_quartic_slice (amrex::Box const& w_face_region,
                  amrex::FArrayBox const& z_face_height,
                  amrex::FArrayBox const& wall_ref_height)
{
    using amrex::Real;

    amrex::Box vertex_box = amrex::surroundingNodes(w_face_region);
    vertex_box.setSmall(2,0);
    vertex_box.setBig(2,0);

    amrex::FArrayBox S(vertex_box, 1, amrex::The_Managed_Arena());

    int const ilo = w_face_region.smallEnd(0), ihi = w_face_region.bigEnd(0);
    int const jlo = w_face_region.smallEnd(1), jhi = w_face_region.bigEnd(1);

    auto const temp_arr = z_face_height.const_array();
    auto const nodal_val_arr = wall_ref_height.const_array();
    auto const cons_state_arr = S.array();

    FitInfo info;

    Real const w[4] = { -one/Real(12.0), Real(7.0)/Real(12.0),
                        Real(7.0)/Real(12.0), -one/Real(12.0) };

    for (int j(jlo); j<=jhi+1; ++j) {
        for (int i(ilo); i<=ihi+1; ++i) {
            Real s(zero);
            for (int b(0); b<4; ++b) {
                int const jj = std::max(std::min(j-2+b,jhi),jlo);
                for (int a(0); a<4; ++a) {
                    int const ii = std::max(std::min(i-2+a,ihi),ilo);
                    s += w[a] * w[b] * temp_arr(ii,jj,0);
                }
            }

            int const im = std::max(i-1,ilo), ip = std::min(i,ihi);
            int const jm = std::max(j-1,jlo), jp = std::min(j,jhi);
            Real const tmin = std::min(std::min(temp_arr(im,jm,0), temp_arr(ip,jm,0)),
                                       std::min(temp_arr(im,jp,0), temp_arr(ip,jp,0)));
            Real const tmax = std::max(std::max(temp_arr(im,jm,0), temp_arr(ip,jm,0)),
                                       std::max(temp_arr(im,jp,0), temp_arr(ip,jp,0)));

            Real const clamped = std::min(std::max(s, tmin), tmax);
            cons_state_arr(i,j,0) = clamped;

            Real q[6];
            for (int a(0); a<6; ++a) {
                int const ii = std::max(std::min(i-3+a,ihi),ilo);
                Real col[6];
                for (int b(0); b<6; ++b) {
                    int const jj = std::max(std::min(j-3+b,jhi),jlo);
                    col[b] = temp_arr(ii,jj,0);
                }
                q[a] = limited_quartic_iface(col);
            }
            Real const e = limited_quartic_iface(q);
            if (e < tmin || e > tmax) {
                cons_state_arr(i,j,0) = e;
                ++info.extrema_count;
                info.max_extremum_excess = std::max(info.max_extremum_excess, std::abs(e - clamped));
            } else if (clamped != s) {
                ++info.n_limited;
                info.max_clamp_change = std::max(info.max_clamp_change, std::abs(s - clamped));
            }
        }
    }
    info.n_grid_nodes = static_cast<int>(vertex_box.numPts());

    info.converged      = true;
    info.iterations     = 0;
    info.damping_retries    = 0;
    info.applied_damping = zero;
    info.deviation_limit  = zero;
    info.min_value      =  std::numeric_limits<Real>::max();
    info.max_value      = -std::numeric_limits<Real>::max();

    for (int j(jlo); j<=jhi+1; ++j) {
        for (int i(ilo); i<=ihi+1; ++i) {
            Real const v = cons_state_arr(i,j,0);
            info.min_value = std::min(info.min_value, v);
            info.max_value = std::max(info.max_value, v);
            info.deviation = std::max(info.deviation, std::abs(v - nodal_val_arr(i,j,0)));
        }
    }
    for (int j(jlo); j<=jhi; ++j) {
        for (int i(ilo); i<=ihi; ++i) {
            Real const a4 = fourth * ( cons_state_arr(i,j,0) + cons_state_arr(i+1,j,0)
                                     + cons_state_arr(i,j+1,0) + cons_state_arr(i+1,j+1,0) );
            Real const r4 = fourth * ( nodal_val_arr(i,j,0) + nodal_val_arr(i+1,j,0)
                                     + nodal_val_arr(i,j+1,0) + nodal_val_arr(i+1,j+1,0) );
            info.max_average_mismatch    = std::max(info.max_average_mismatch,
                                                 std::abs(a4 - temp_arr(i,j,0)));
            info.direct_fit_error = std::max(info.direct_fit_error,
                                                 std::abs(r4 - temp_arr(i,j,0)));
        }
    }
    info.last_residual = info.max_average_mismatch;

    return {std::move(S), info};
}

inline amrex::FArrayBox
fit_vertex_height_slice (amrex::Box const& z_face_slice_box,
                                amrex::Geometry const& geom,
                                amrex::FArrayBox const& z_face_height_slice,
                                int slice_k,
                                std::string const& src_tag_str,
                                NodalTerrainScheme method)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(z_face_slice_box.ok() && z_face_slice_box.length(2) == 1,
                                     "fit_vertex_height_slice: the input slice is empty "
                                     "or spans more than one z level -- check that the source "
                                     "heights were read successfully.");

    amrex::Gpu::streamSynchronize();

    amrex::Box vertex_box = amrex::surroundingNodes(z_face_slice_box);
    vertex_box.setSmall(2, 0);
    vertex_box.setBig(2, 0);

    amrex::FArrayBox z_vertex_slice(vertex_box, 1, amrex::The_Managed_Arena());

    int const ioproc = amrex::ParallelDescriptor::IOProcessorNumber();

    int fit_failed = 0;

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        amrex::Real source_lo =  std::numeric_limits<amrex::Real>::max();
        amrex::Real source_hi = -std::numeric_limits<amrex::Real>::max();
        {
            auto const src_cell_view = z_face_height_slice.const_array();
            amrex::LoopOnCpu(z_face_slice_box, [=,&source_lo,&source_hi] (int i, int j, int  ) noexcept
            {
                source_lo = std::min(source_lo, src_cell_view(i,j,0));
                source_hi = std::max(source_hi, src_cell_view(i,j,0));
            });
        }
        amrex::Real const src_range = std::max(source_hi - source_lo, amrex::Real(1.0));
        amrex::Real const slack  = std::max(amrex::Real(0.5) * src_range, amrex::Real(10.0));

        auto in_range = [=] (FitInfo const& si) noexcept -> bool
        {
            return std::isfinite(si.min_value) && std::isfinite(si.max_value) &&
                   (si.min_value >= source_lo - slack) && (si.max_value <= source_hi + slack);
        };

        VertexHeightFit height_solver(z_face_slice_box, geom);
        amrex::FArrayBox wall_ref_height = height_solver.makeBaselineField(z_face_height_slice);

        if (method == NodalTerrainScheme::Limited4) {
            std::pair<amrex::FArrayBox,FitInfo> result = limited_quartic_slice(z_face_slice_box,
                                                                           z_face_height_slice, wall_ref_height);
            FitInfo const& info = result.second;
            amrex::Print() << "Nodal reconstruction at k = " << slice_k << ": limited fourth order (limited4)"
                           << "\n    nodal heights in [" << info.min_value << ", " << info.max_value
                           << "] m vs " << src_tag_str << " in [" << source_lo << ", " << source_hi << "] m"
                           << "\n    max |avg4(nodal) - " << src_tag_str << "| = " << info.max_average_mismatch
                           << " m (direct interpolation gives " << info.direct_fit_error << " m)"
                           << "\n    max deviation from direct interpolation = " << info.deviation
                           << " m"
                           << "\n    " << info.n_limited << " of " << info.n_grid_nodes
                           << " nodes clamped to the range of their four cells (largest change "
                           << info.max_clamp_change << " m); " << info.extrema_count
                           << " kept as smooth extrema beyond it (by up to " << info.max_extremum_excess
                           << " m)" << std::endl;

            if (!in_range(info)) { fit_failed = 1; }

            z_vertex_slice.copy<amrex::RunOn::Host>(result.first, vertex_box, 0, vertex_box, 0, 1);
        } else {
            std::pair<amrex::FArrayBox,FitInfo> result = invert_average_slice(z_face_slice_box,
                                                                                z_face_height_slice, wall_ref_height);
            FitInfo info = result.second;
            bool const exact_fit_ok = in_range(info);

            if (exact_fit_ok) {
                amrex::Print() << "Nodal reconstruction at k = " << slice_k << ": exact de-averaging"
                               << "\n    nodal heights in [" << info.min_value << ", " << info.max_value
                               << "] m vs " << src_tag_str << " in [" << source_lo << ", " << source_hi << "] m"
                               << "\n    max |avg4(nodal) - " << src_tag_str << "| = " << info.max_average_mismatch
                               << " m (direct interpolation gives " << info.direct_fit_error << " m)"
                               << "\n    max deviation from direct interpolation = " << info.deviation
                               << " m" << std::endl;
            } else {
                amrex::Print() << "WARNING: exact de-averaging at k = " << slice_k
                               << " gives nodal heights in [" << info.min_value << ", " << info.max_value
                               << "] m, outside the range of the " << src_tag_str << " ["
                               << source_lo << ", " << source_hi << "] m.\n"
                               << "         Falling back to the regularized least-squares fit, which "
                                  "does NOT reproduce the " << src_tag_str << " exactly; the w-face "
                                  "heights will differ from the source by the error reported below.\n";

                amrex::Real const tol = amrex::Real(1.e-10);
                result = height_solver.solve(z_face_height_slice, wall_ref_height, SmoothnessOperator::GradientOp, tol);
                info   = result.second;

                if (!info.converged) {
                    amrex::Print() << "WARNING: Nodal reconstruction did not converge at k = " << slice_k
                                   << "; residual is: " << info.last_residual
                                   << " and requested tolerance was: " << tol << "\n";
                }

                amrex::Print() << "Nodal reconstruction at k = " << slice_k << ": "
                               << info.iterations << " CG iterations, " << info.damping_retries
                               << " damping_retries, applied_damping " << info.applied_damping
                               << "\n    nodal heights in [" << info.min_value << ", " << info.max_value
                               << "] m vs " << src_tag_str << " in [" << source_lo << ", " << source_hi << "] m"
                               << "\n    max |avg4(nodal) - " << src_tag_str << "| = " << info.max_average_mismatch
                               << " m (direct interpolation gives " << info.direct_fit_error << " m)"
                               << "\n    max deviation from direct interpolation = " << info.deviation
                               << " m (cap " << info.deviation_limit << " m)" << std::endl;

                if (!in_range(info)) { fit_failed = 1; }
            }

            z_vertex_slice.copy<amrex::RunOn::Host>(result.first, vertex_box, 0, vertex_box, 0, 1);
        }
    }

    amrex::ParallelDescriptor::Bcast(&fit_failed, 1, ioproc);
    if (fit_failed) {
        amrex::Abort("Nodal reconstruction produced heights far outside the range of the "
                     + src_tag_str + "; the reconstruction is not usable as terrain.");
    }

    amrex::ParallelDescriptor::Bcast(z_vertex_slice.dataPtr(), z_vertex_slice.size(), ioproc);

    return z_vertex_slice;
}

#endif
