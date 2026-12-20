#ifndef ATMSIM_DROP_MAC_INTERPOLATE_H_
#define ATMSIM_DROP_MAC_INTERPOLATE_H_

#include <string>

#include <AMReX_Algorithm.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <AMReX_REAL.H>
#include <AMReX_TracerParticle_mod_K.H>

#include "AtmSim_IndexMap.H"
#include "AtmSim_NumConst.H"

enum class DropNormalScheme : int {
    linear = 0,
    lagrange_quadratic_noslip,
    lagrange_quadratic_onesided,
    solenoidal_consistent
};

enum class DropTangentialScheme : int {
    ext_dir = 0,
    foextrap,
    reflect_odd,
    solenoidal_noslip
};

enum class DropTimeStepper : int {
    explicit_euler = 0,
    rk2
};

namespace DropAdvection {

inline const char* normalSchemeName (DropNormalScheme m) noexcept
{
    switch (m) {
    case DropNormalScheme::linear:                  return "linear";
    case DropNormalScheme::lagrange_quadratic_noslip:   return "lagrange_quadratic_noslip";
    case DropNormalScheme::lagrange_quadratic_onesided: return "lagrange_quadratic_onesided";
    case DropNormalScheme::solenoidal_consistent:      return "solenoidal_consistent";
    }
    return "unknown";
}

inline const char* tangentialSchemeName (DropTangentialScheme m) noexcept
{
    switch (m) {
    case DropTangentialScheme::ext_dir:        return "ext_dir";
    case DropTangentialScheme::foextrap:       return "foextrap";
    case DropTangentialScheme::reflect_odd:    return "reflect_odd";
    case DropTangentialScheme::solenoidal_noslip: return "solenoidal_noslip";
    }
    return "unknown";
}

inline const char* timeStepperName (DropTimeStepper m) noexcept
{
    switch (m) {
    case DropTimeStepper::explicit_euler: return "explicit_euler";
    case DropTimeStepper::rk2:           return "rk2";
    }
    return "unknown";
}

inline bool parseNormalScheme (const std::string& s, DropNormalScheme& out) noexcept
{
    if (s == "linear") {
        out = DropNormalScheme::linear;
        return true;
    }
    if (s == "lagrange_quadratic_noslip") {
        out = DropNormalScheme::lagrange_quadratic_noslip;
        return true;
    }
    if (s == "lagrange_quadratic_onesided") {
        out = DropNormalScheme::lagrange_quadratic_onesided;
        return true;
    }
    if (s == "solenoidal_consistent") {
        out = DropNormalScheme::solenoidal_consistent;
        return true;
    }
    return false;
}

inline bool parseTangentialScheme (const std::string& s, DropTangentialScheme& out) noexcept
{
    if (s == "ext_dir") {
        out = DropTangentialScheme::ext_dir;
        return true;
    }
    if (s == "foextrap") {
        out = DropTangentialScheme::foextrap;
        return true;
    }
    if (s == "reflect_odd") {
        out = DropTangentialScheme::reflect_odd;
        return true;
    }
    if (s == "solenoidal_noslip") {
        out = DropTangentialScheme::solenoidal_noslip;
        return true;
    }
    return false;
}

inline bool parseTimeStepper (const std::string& s, DropTimeStepper& out) noexcept
{
    if (s == "explicit_euler" || s == "euler") {
        out = DropTimeStepper::explicit_euler;
        return true;
    }
    if (s == "rk2" || s == "midpoint") {
        out = DropTimeStepper::rk2;
        return true;
    }
    return false;
}

inline bool reconcileWallSchemes (DropNormalScheme normal_scheme,
                                          DropTangentialScheme& tangential_scheme,
                                          bool tangential_set_by_user,
                                          std::string& failure_reason)
{
    if (normal_scheme == DropNormalScheme::solenoidal_consistent) {
        if (!tangential_set_by_user) {
            tangential_scheme = DropTangentialScheme::solenoidal_noslip;
        } else if (tangential_scheme != DropTangentialScheme::solenoidal_noslip &&
                   tangential_scheme != DropTangentialScheme::foextrap) {
            failure_reason = "wall_normal_interp = solenoidal_consistent requires a cell-average-preserving "
                      "wall_tangential_interp (solenoidal_noslip or foextrap); got '" +
                      std::string(tangentialSchemeName(tangential_scheme)) + "'";
            return false;
        }
    }
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool isNonPenetratingBoundary (ATMSIM_BC bc) noexcept
{
    return (bc == ATMSIM_BC::viscous_wall ||
            bc == ATMSIM_BC::inviscid_wall    ||
            bc == ATMSIM_BC::sfc_layer ||
            bc == ATMSIM_BC::symmetry);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool isWallShearBoundary (ATMSIM_BC bc) noexcept
{
    return (bc == ATMSIM_BC::viscous_wall ||
            bc == ATMSIM_BC::sfc_layer);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool macGhostHoldsWallVelocity (ATMSIM_BC bc) noexcept
{
    return (bc == ATMSIM_BC::viscous_wall);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void tangentialStencilWeights1D (amrex::Real xi,
                          int dom_lo,
                          int dom_hi,
                          bool is_per,
                          ATMSIM_BC bc_lo,
                          ATMSIM_BC bc_hi,
                          DropTangentialScheme tangential_method,
                          bool solenoidal_mode,
                          int& jb,
                          amrex::Real& w0,
                          amrex::Real& w1) noexcept
{
    const amrex::Real lj = xi - amrex::Real(0.5);
    jb = static_cast<int>(amrex::Math::floor(lj));
    const amrex::Real sy = lj - static_cast<amrex::Real>(jb);

    if (!is_per && jb == dom_lo - 1 && isNonPenetratingBoundary(bc_lo)) {
        const amrex::Real eta = amrex::Clamp(xi - static_cast<amrex::Real>(dom_lo),
                                             amrex::Real(0.0), amrex::Real(0.5));
        if (isWallShearBoundary(bc_lo)) {
            const bool ghost_holds_wall_vel = macGhostHoldsWallVelocity(bc_lo);
            if (tangential_method == DropTangentialScheme::foextrap) {
                w0 = amrex::Real(0.0);
                w1 = amrex::Real(1.0);
                return;
            } else if (tangential_method == DropTangentialScheme::reflect_odd) {
                const amrex::Real phi = amrex::Real(2.0) * eta;
                w0 = ghost_holds_wall_vel ? (amrex::Real(1.0) - phi) : amrex::Real(0.0);
                w1 = phi;
                return;
            } else if (tangential_method == DropTangentialScheme::solenoidal_noslip) {
                const amrex::Real phi = eta * (amrex::Real(8.0) - amrex::Real(12.0) * eta);
                w0 = ghost_holds_wall_vel ? (amrex::Real(1.0) - phi) : amrex::Real(0.0);
                w1 = phi;
                return;
            }
        } else if (solenoidal_mode) {
            w0 = amrex::Real(0.0);
            w1 = amrex::Real(1.0);
            return;
        }
    }

    if (!is_per && jb == dom_hi && isNonPenetratingBoundary(bc_hi)) {
        const amrex::Real eta = amrex::Clamp(static_cast<amrex::Real>(dom_hi + 1) - xi,
                                             amrex::Real(0.0), amrex::Real(0.5));
        if (isWallShearBoundary(bc_hi)) {
            const bool ghost_holds_wall_vel = macGhostHoldsWallVelocity(bc_hi);
            if (tangential_method == DropTangentialScheme::foextrap) {
                w0 = amrex::Real(1.0);
                w1 = amrex::Real(0.0);
                return;
            } else if (tangential_method == DropTangentialScheme::reflect_odd) {
                const amrex::Real phi = amrex::Real(2.0) * eta;
                w0 = phi;
                w1 = ghost_holds_wall_vel ? (amrex::Real(1.0) - phi) : amrex::Real(0.0);
                return;
            } else if (tangential_method == DropTangentialScheme::solenoidal_noslip) {
                const amrex::Real phi = eta * (amrex::Real(8.0) - amrex::Real(12.0) * eta);
                w0 = phi;
                w1 = ghost_holds_wall_vel ? (amrex::Real(1.0) - phi) : amrex::Real(0.0);
                return;
            }
        } else if (solenoidal_mode) {
            w0 = amrex::Real(1.0);
            w1 = amrex::Real(0.0);
            return;
        }
    }

    w0 = amrex::Real(1.0) - sy;
    w1 = sy;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void normalStencilWeights1D (amrex::Real xi,
                      int dom_lo,
                      int dom_hi,
                      bool is_per,
                      ATMSIM_BC bc_lo,
                      ATMSIM_BC bc_hi,
                      DropNormalScheme normal_method,
                      DropTangentialScheme tangential_method,
                      int& nfaces,
                      int idx[3],
                      amrex::Real wt[3]) noexcept
{
    const int ncell = dom_hi - dom_lo + 1;

    if (normal_method == DropNormalScheme::solenoidal_consistent) {
        if (!is_per && isNonPenetratingBoundary(bc_lo) &&
            xi <= static_cast<amrex::Real>(dom_lo) + amrex::Real(0.5))
        {
            const amrex::Real eta = amrex::Clamp(xi - static_cast<amrex::Real>(dom_lo),
                                                 amrex::Real(0.0), amrex::Real(0.5));
            const bool use_wall_shear_poly = isWallShearBoundary(bc_lo) &&
                                         (tangential_method == DropTangentialScheme::solenoidal_noslip);
            const amrex::Real alpha = use_wall_shear_poly
                ? (eta * eta * (amrex::Real(4.0) - amrex::Real(4.0) * eta))
                : eta;
            nfaces = 2;
            idx[0] = dom_lo;
            idx[1] = dom_lo + 1;
            idx[2] = dom_lo + 1;
            wt[0]  = amrex::Real(1.0) - alpha;
            wt[1]  = alpha;
            wt[2]  = amrex::Real(0.0);
            return;
        }

        if (!is_per && isNonPenetratingBoundary(bc_hi) &&
            xi >= static_cast<amrex::Real>(dom_hi) + amrex::Real(0.5))
        {
            const amrex::Real eta = amrex::Clamp(static_cast<amrex::Real>(dom_hi + 1) - xi,
                                                 amrex::Real(0.0), amrex::Real(0.5));
            const bool use_wall_shear_poly = isWallShearBoundary(bc_hi) &&
                                         (tangential_method == DropTangentialScheme::solenoidal_noslip);
            const amrex::Real alpha = use_wall_shear_poly
                ? (eta * eta * (amrex::Real(4.0) - amrex::Real(4.0) * eta))
                : eta;
            nfaces = 2;
            idx[0] = dom_hi;
            idx[1] = dom_hi + 1;
            idx[2] = dom_hi + 1;
            wt[0]  = alpha;
            wt[1]  = amrex::Real(1.0) - alpha;
            wt[2]  = amrex::Real(0.0);
            return;
        }

        if (!is_per && ncell < 2 && isNonPenetratingBoundary(bc_lo) && isNonPenetratingBoundary(bc_hi)) {
            const amrex::Real eta = amrex::Clamp(xi - static_cast<amrex::Real>(dom_lo),
                                                 amrex::Real(0.0), amrex::Real(1.0));
            nfaces = 2;
            idx[0] = dom_lo;
            idx[1] = dom_lo + 1;
            idx[2] = dom_lo + 1;
            wt[0]  = amrex::Real(1.0) - eta;
            wt[1]  = eta;
            wt[2]  = amrex::Real(0.0);
            return;
        }

        int k = static_cast<int>(amrex::Math::floor(xi - amrex::Real(0.5)));
        if (!is_per) {
            if (isNonPenetratingBoundary(bc_lo) && k < dom_lo)     { k = dom_lo; }
            if (isNonPenetratingBoundary(bc_hi) && k > dom_hi - 1) { k = dom_hi - 1; }
        }
        const amrex::Real s = xi - (static_cast<amrex::Real>(k) + amrex::Real(0.5));
        const amrex::Real om = amrex::Real(1.0) - s;
        nfaces = 3;
        idx[0] = k;
        idx[1] = k + 1;
        idx[2] = k + 2;
        wt[0]  = amrex::Real(0.5) * om * om;
        wt[1]  = amrex::Real(0.5) + s - s * s;
        wt[2]  = amrex::Real(0.5) * s * s;
        return;
    }

    int i0 = static_cast<int>(amrex::Math::floor(xi));

    if (!is_per && i0 == dom_lo && isNonPenetratingBoundary(bc_lo)) {
        const amrex::Real eta = amrex::Clamp(xi - static_cast<amrex::Real>(dom_lo),
                                             amrex::Real(0.0), amrex::Real(1.0));
        if (normal_method == DropNormalScheme::lagrange_quadratic_noslip && isWallShearBoundary(bc_lo)) {
            nfaces = 2;
            idx[0] = dom_lo;
            idx[1] = dom_lo + 1;
            idx[2] = dom_lo + 1;
            wt[0]  = amrex::Real(1.0) - eta * eta;
            wt[1]  = eta * eta;
            wt[2]  = amrex::Real(0.0);
            return;
        }
        if (normal_method == DropNormalScheme::lagrange_quadratic_onesided && ncell >= 2) {
            nfaces = 3;
            idx[0] = dom_lo;
            idx[1] = dom_lo + 1;
            idx[2] = dom_lo + 2;
            wt[0]  = amrex::Real(0.5) * (eta - amrex::Real(1.0)) * (eta - amrex::Real(2.0));
            wt[1]  = eta * (amrex::Real(2.0) - eta);
            wt[2]  = amrex::Real(0.5) * eta * (eta - amrex::Real(1.0));
            return;
        }
    }

    if (!is_per && i0 == dom_hi && isNonPenetratingBoundary(bc_hi)) {
        const amrex::Real eta = amrex::Clamp(static_cast<amrex::Real>(dom_hi + 1) - xi,
                                             amrex::Real(0.0), amrex::Real(1.0));
        if (normal_method == DropNormalScheme::lagrange_quadratic_noslip && isWallShearBoundary(bc_hi)) {
            nfaces = 2;
            idx[0] = dom_hi;
            idx[1] = dom_hi + 1;
            idx[2] = dom_hi + 1;
            wt[0]  = eta * eta;
            wt[1]  = amrex::Real(1.0) - eta * eta;
            wt[2]  = amrex::Real(0.0);
            return;
        }
        if (normal_method == DropNormalScheme::lagrange_quadratic_onesided && ncell >= 2) {
            nfaces = 3;
            idx[0] = dom_hi - 1;
            idx[1] = dom_hi;
            idx[2] = dom_hi + 1;
            wt[0]  = amrex::Real(0.5) * eta * (eta - amrex::Real(1.0));
            wt[1]  = eta * (amrex::Real(2.0) - eta);
            wt[2]  = amrex::Real(0.5) * (eta - amrex::Real(1.0)) * (eta - amrex::Real(2.0));
            return;
        }
    }

    const amrex::Real sx = xi - static_cast<amrex::Real>(i0);
    nfaces = 2;
    idx[0] = i0;
    idx[1] = i0 + 1;
    idx[2] = i0 + 1;
    wt[0]  = amrex::Real(1.0) - sx;
    wt[1]  = sx;
    wt[2]  = amrex::Real(0.0);
}

template <typename P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void clampParticleToVelDomain (
    P& p,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& plo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxi,
    const amrex::Box& domain,
    const amrex::GpuArray<bool, AMREX_SPACEDIM>& is_per,
    const amrex::GpuArray<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM>& umac) noexcept
{
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const amrex::Real dx = amrex::Real(1.0) / dxi[d];
        const amrex::Real eps = amrex::Real(1.0e-6) * dx;

        amrex::Real xi_lower = static_cast<amrex::Real>(umac[d].begin[d]);
        amrex::Real xi_upper = static_cast<amrex::Real>(umac[d].end[d]) - amrex::Real(1.5);
        for (int b = 0; b < AMREX_SPACEDIM; ++b) {
            if (b != d) {
                xi_lower = amrex::max(xi_lower, static_cast<amrex::Real>(umac[b].begin[d]) + amrex::Real(0.5));
                xi_upper = amrex::min(xi_upper, static_cast<amrex::Real>(umac[b].end[d])   - amrex::Real(0.5));
            }
        }
        if (!is_per[d]) {
            xi_lower = amrex::max(xi_lower, static_cast<amrex::Real>(domain.smallEnd(d)));
            xi_upper = amrex::min(xi_upper, static_cast<amrex::Real>(domain.bigEnd(d) + 1));
        }

        const amrex::Real pos_lower = plo[d] + xi_lower * dx + eps;
        const amrex::Real pos_upper = plo[d] + xi_upper * dx - eps;
        if (pos_lower <= pos_upper) {
            p.pos(d) = static_cast<amrex::ParticleReal>(
                amrex::Clamp(static_cast<amrex::Real>(p.pos(d)), pos_lower, pos_upper));
        }
    }
}

template <typename P, typename T>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void sample_mac_velocity (
    const P& p,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& plo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxi,
    const amrex::GpuArray<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM>& umac,
    T* val,
    const amrex::Box& domain,
    const amrex::GpuArray<bool, AMREX_SPACEDIM>& is_per,
    const amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>& bc_kinds,
    DropNormalScheme normal_method,
    DropTangentialScheme tangential_method) noexcept
{
    if (normal_method == DropNormalScheme::linear &&
        tangential_method == DropTangentialScheme::ext_dir)
    {
        amrex::mac_interpolate(p, plo, dxi, umac, val);
        return;
    }

#if (AMREX_SPACEDIM == 3)
    const amrex::Real xi[3] = {
        (static_cast<amrex::Real>(p.pos(0)) - plo[0]) * dxi[0],
        (static_cast<amrex::Real>(p.pos(1)) - plo[1]) * dxi[1],
        (static_cast<amrex::Real>(p.pos(2)) - plo[2]) * dxi[2]
    };
    const int dlo[3] = { domain.smallEnd(0), domain.smallEnd(1), domain.smallEnd(2) };
    const int dhi[3] = { domain.bigEnd(0),   domain.bigEnd(1),   domain.bigEnd(2)   };
    const bool solenoidal_mode = (normal_method == DropNormalScheme::solenoidal_consistent);

    int stencil_base_index[3];
    amrex::Real tw0[3], tw1[3];
    for (int d = 0; d < 3; ++d) {
        tangentialStencilWeights1D(xi[d], dlo[d], dhi[d], is_per[d],
                            bc_kinds[d], bc_kinds[d + 3],
                            tangential_method, solenoidal_mode,
                            stencil_base_index[d], tw0[d], tw1[d]);
    }

    for (int a = 0; a < 3; ++a) {
        int nf = 0;
        int nidx[3] = {0, 0, 0};
        amrex::Real nwt[3] = {amrex::Real(0), amrex::Real(0), amrex::Real(0)};
        normalStencilWeights1D(xi[a], dlo[a], dhi[a], is_per[a],
                        bc_kinds[a], bc_kinds[a + 3],
                        normal_method, tangential_method,
                        nf, nidx, nwt);

        const int b1 = (a == 0) ? 1 : 0;
        const int b2 = (a == 2) ? 1 : 2;
        const auto& arr = umac[a];

        amrex::Real sum = amrex::Real(0.0);
        for (int m = 0; m < nf; ++m) {
            if (nwt[m] == amrex::Real(0.0)) { continue; }
            for (int t1 = 0; t1 < 2; ++t1) {
                const amrex::Real wb1 = (t1 == 0) ? tw0[b1] : tw1[b1];
                if (wb1 == amrex::Real(0.0)) { continue; }
                for (int t2 = 0; t2 < 2; ++t2) {
                    const amrex::Real wb2 = (t2 == 0) ? tw0[b2] : tw1[b2];
                    if (wb2 == amrex::Real(0.0)) { continue; }
                    int c[3];
                    c[a]  = nidx[m];
                    c[b1] = stencil_base_index[b1] + t1;
                    c[b2] = stencil_base_index[b2] + t2;
                    sum += nwt[m] * wb1 * wb2 * arr(c[0], c[1], c[2], 0);
                }
            }
        }
        val[a] = static_cast<T>(sum);
    }
#else
    amrex::ignore_unused(domain, is_per, bc_kinds, normal_method, tangential_method);
    amrex::mac_interpolate(p, plo, dxi, umac, val);
#endif
}

}

#endif
