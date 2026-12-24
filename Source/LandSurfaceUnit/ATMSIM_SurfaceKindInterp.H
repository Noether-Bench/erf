#ifndef ATMSIM_INDICATOR_INTERP_H_
#define ATMSIM_INDICATOR_INTERP_H_

#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFInterp_C.H>
#include <AMReX_MultiFab.H>

#include <limits>

class IndicatorLinearInterp
    : public amrex::Interpolater
{
public:
    explicit IndicatorLinearInterp (int num_indicators = 1) : m_num_indicators(num_indicators) {}

    amrex::Box CoarseBox (const amrex::Box& fine, const amrex::IntVect& ratio) override
    {
        amrex::Box crse = amrex::coarsen(fine, ratio);
        for (int dim = 0; dim < AMREX_SPACEDIM; ++dim) {
            if (ratio[dim] > 1) { crse.grow(dim, 1); }
        }
        return crse;
    }

    amrex::Box CoarseBox (const amrex::Box& fine, int ratio) override
    {
        return CoarseBox(fine, amrex::IntVect(ratio));
    }

    void interp (const amrex::FArrayBox& crse, int crse_comp,
                 amrex::FArrayBox& fine, int fine_comp, int ncomp,
                 const amrex::Box& fine_region, const amrex::IntVect& ratio,
                 const amrex::Geometry& crse_geom, const amrex::Geometry&  ,
                 amrex::Vector<amrex::BCRec> const& bcr,
                 int  , int  , amrex::RunOn runon) override;

private:
    int m_num_indicators;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void indicator_mcslope (int i, int j, int k, amrex::Array4<amrex::Real> const& slope,
                    int ns, int slope_stride,
                    amrex::Array4<amrex::Real const> const& u, int nu, int nm,
                    amrex::Box const& domain, amrex::IntVect const& ratio,
                    amrex::BCRec const& bc) noexcept
{
    using amrex::Real;
    const Real m0 = u(i,j,k,nm);
    auto same = [&] (int ii, int jj, int kk) { return u(ii,jj,kk,nm) == m0; };

    Real sx = Real(0.);
    Real sy = Real(0.);
    Real sz = Real(0.);

    if (ratio[0] > 1 && same(i-1,j,k) && same(i+1,j,k)) {
        Real dc = amrex::mf_compute_slopes_x(i, j, k, u, nu, domain, bc);
        Real df = Real(2.0) * (u(i+1,j,k,nu) - u(i  ,j,k,nu));
        Real db = Real(2.0) * (u(i  ,j,k,nu) - u(i-1,j,k,nu));
        sx = (df*db >= Real(0.0)) ? amrex::min(std::abs(df),std::abs(db)) : Real(0.);
        sx = std::copysign(Real(1.),dc)*amrex::min(sx,std::abs(dc));
    }
    if (ratio[1] > 1 && same(i,j-1,k) && same(i,j+1,k)) {
        Real dc = amrex::mf_compute_slopes_y(i, j, k, u, nu, domain, bc);
        Real df = Real(2.0) * (u(i,j+1,k,nu) - u(i,j  ,k,nu));
        Real db = Real(2.0) * (u(i,j  ,k,nu) - u(i,j-1,k,nu));
        sy = (df*db >= Real(0.0)) ? amrex::min(std::abs(df),std::abs(db)) : Real(0.);
        sy = std::copysign(Real(1.),dc)*amrex::min(sy,std::abs(dc));
    }
    if (ratio[2] > 1 && same(i,j,k-1) && same(i,j,k+1)) {
        Real dc = amrex::mf_compute_slopes_z(i, j, k, u, nu, domain, bc);
        Real df = Real(2.0) * (u(i,j,k+1,nu) - u(i,j,k  ,nu));
        Real db = Real(2.0) * (u(i,j,k  ,nu) - u(i,j,k-1,nu));
        sz = (df*db >= Real(0.0)) ? amrex::min(std::abs(df),std::abs(db)) : Real(0.);
        sz = std::copysign(Real(1.),dc)*amrex::min(sz,std::abs(dc));
    }

    Real alpha = Real(1.0);
    if (sx != Real(0.0) || sy != Real(0.0) || sz != Real(0.0)) {
        Real dumax = std::abs(sx) * Real(ratio[0]-1)/Real(2*ratio[0])
            +        std::abs(sy) * Real(ratio[1]-1)/Real(2*ratio[1])
            +        std::abs(sz) * Real(ratio[2]-1)/Real(2*ratio[2]);
        Real umax = u(i,j,k,nu);
        Real umin = u(i,j,k,nu);
        const int ilim = ratio[0] > 1 ? 1 : 0;
        const int jlim = ratio[1] > 1 ? 1 : 0;
        const int klim = ratio[2] > 1 ? 1 : 0;
        for (int koff = -klim; koff <= klim; ++koff) {
        for (int joff = -jlim; joff <= jlim; ++joff) {
        for (int ioff = -ilim; ioff <= ilim; ++ioff) {
            if (same(i+ioff,j+joff,k+koff)) {
                umin = amrex::min(umin, u(i+ioff,j+joff,k+koff,nu));
                umax = amrex::max(umax, u(i+ioff,j+joff,k+koff,nu));
            }
        }}}
        dumax = dumax == Real(0.) ? Real(1.) : dumax;
        if (dumax * alpha > (umax - u(i,j,k,nu))) {
            alpha = (umax - u(i,j,k,nu)) / dumax;
        }
        if (dumax * alpha > (u(i,j,k,nu) - umin)) {
            alpha = (u(i,j,k,nu) - umin) / dumax;
        }
    }

    slope(i,j,k,ns         ) = sx * alpha;
    slope(i,j,k,ns+  slope_stride) = sy * alpha;
    slope(i,j,k,ns+2*slope_stride) = sz * alpha;
}

inline void
IndicatorLinearInterp::interp (const amrex::FArrayBox& crse, int crse_comp,
                         amrex::FArrayBox& fine, int fine_comp, int ncomp,
                         const amrex::Box& fine_region, const amrex::IntVect& ratio,
                         const amrex::Geometry& crse_geom, const amrex::Geometry&  ,
                         amrex::Vector<amrex::BCRec> const& bcr,
                         int  , int  , amrex::RunOn runon)
{
    using namespace amrex;
    const int num_indicators   = m_num_indicators;
    const int field_count = ncomp - num_indicators;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(field_count >= 1 && (num_indicators == 1 || num_indicators == field_count),
        "IndicatorLinearInterp interpolates field_count fields followed by 1 or field_count type indicators");
    AMREX_ASSERT(fine.box().contains(fine_region));
    AMREX_ASSERT(!bcr.empty());

    const Box& cdomain = crse_geom.Domain();
    Array4<Real const> const& crsearr = crse.const_array();
    Array4<Real> const& finearr = fine.array();

    Box cslope_bx = CoarseBox(fine_region, ratio);
    for (int dim = 0; dim < AMREX_SPACEDIM; ++dim) {
        if (ratio[dim] > 1) { cslope_bx.grow(dim, -1); }
    }
    const bool run_on_gpu = (runon == RunOn::Gpu && Gpu::inLaunchRegion());
    FArrayBox ccfab(cslope_bx, AMREX_SPACEDIM*field_count, run_on_gpu ? The_Async_Arena() : The_Cpu_Arena());
    Array4<Real> const& tmp = ccfab.array();
    Array4<Real const> const& ctmp = ccfab.const_array();

    const BCRec bc = bcr[0];
    const int indicator_comp = crse_comp + field_count;

    AMREX_HOST_DEVICE_PARALLEL_FOR_4D_FLAG(runon, cslope_bx, field_count, i, j, k, n,
    {
        const int nm = indicator_comp + (num_indicators == 1 ? 0 : n);
        indicator_mcslope(i, j, k, tmp, n, field_count, crsearr, crse_comp+n, nm, cdomain, ratio, bc);
    });

    AMREX_HOST_DEVICE_PARALLEL_FOR_4D_FLAG(runon, fine_region, ncomp, i, j, k, n,
    {
        if (n < field_count) {
            mf_cell_cons_lin_interp(i, j, k, n, finearr, fine_comp, ctmp, crsearr, crse_comp,
                                    field_count, ratio);
        } else {
            finearr(i,j,k,fine_comp+n) = crsearr(amrex::coarsen(i,ratio[0]),
                                                 amrex::coarsen(j,ratio[1]),
                                                 amrex::coarsen(k,ratio[2]), crse_comp+n);
        }
    });
}

inline void
interp_by_kind_packed (amrex::MultiFab& fine_dest, amrex::MultiFab& csrc, int num_indicators,
                       const amrex::Geometry& cgeom, const amrex::Geometry& fgeom,
                       const amrex::IntVect& ratio, const amrex::BCRec& bc)
{
    using namespace amrex;
    const int ntot   = csrc.nComp();
    const int field_count = ntot - num_indicators;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fine_dest.nComp() == ntot,
        "interp_by_kind_packed: csrc and fine_dest have different numbers of components");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(field_count >= 1 && (num_indicators == 1 || num_indicators == field_count),
        "interp_by_kind_packed: the indicators need 1 component or one per field");
    IndicatorLinearInterp indicator_interp(num_indicators);

    csrc.setDomainBndry(std::numeric_limits<Real>::quiet_NaN(), field_count, num_indicators, cgeom);

    const Vector<BCRec> bcs(ntot, bc);
    InterpFromCoarseLevel(fine_dest, fine_dest.nGrowVect(), IntVect(0), csrc, 0, 0, ntot,
                          cgeom, fgeom, ratio, &indicator_interp, bcs, 0);
}

inline void
interp_by_indicator (amrex::MultiFab& dst, const amrex::MultiFab& src,
                const amrex::MultiFab& indicator,
                const amrex::Geometry& cgeom, const amrex::Geometry& fgeom,
                const amrex::IntVect& ratio,
                const amrex::Vector<amrex::BCRec>& bcs, int bcscomp)
{
    using namespace amrex;
    const int field_count = src.nComp();
    const int num_indicators   = indicator.nComp();
    const int ntot   = field_count + num_indicators;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dst.nComp() == field_count,
        "interp_by_indicator: src and dst have different numbers of components");

    MultiFab csrc(src.boxArray(), src.DistributionMap(), ntot, src.nGrowVect());
    MultiFab::Copy(csrc, src, 0, 0, field_count, src.nGrowVect());
    csrc.setVal(std::numeric_limits<Real>::quiet_NaN(), field_count, num_indicators, src.nGrowVect());
    csrc.ParallelCopy(indicator, 0, field_count, num_indicators, indicator.nGrowVect(), src.nGrowVect(),
                      cgeom.periodicity());

    MultiFab fine_dest(dst.boxArray(), dst.DistributionMap(), ntot, dst.nGrowVect());
    MultiFab::Copy(fine_dest, dst, 0, 0, field_count, dst.nGrowVect());
    fine_dest.setVal(Real(0.0), field_count, num_indicators, dst.nGrowVect());

    interp_by_kind_packed(fine_dest, csrc, num_indicators, cgeom, fgeom, ratio, bcs[bcscomp]);
    MultiFab::Copy(dst, fine_dest, 0, 0, field_count, dst.nGrowVect());
}

#endif
