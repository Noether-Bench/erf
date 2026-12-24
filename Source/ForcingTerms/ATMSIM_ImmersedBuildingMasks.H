#ifndef ATMSIM_IMMERSED_BUILDING_MASKS_H_
#define ATMSIM_IMMERSED_BUILDING_MASKS_H_

#include <AMReX_Array4.H>
#include <AMReX_REAL.H>
#include <AMReX_GpuQualifiers.H>

#include "AtmSim_NumConst.H"

namespace bld_masks {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real binarize (amrex::Real b, bool cross_span) noexcept
{
    return cross_span ? ((b >= half_value) ? amrex::Real(one) : amrex::Real(zero)) : b;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real unsnapped_blank (const amrex::Array4<const amrex::Real>& t, const amrex::Array4<const amrex::Real>& tf,
                            int i, int j, int k, int io, int jo, int ko) noexcept
{
    return (tf) ? tf(i,j,k) : half_value * (t(i,j,k) + t(i-io,j-jo,k-ko));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real face_blank_value (const amrex::Array4<const amrex::Real>& t, const amrex::Array4<const amrex::Real>& tf,
                        int i, int j, int k, int io, int jo, int ko, bool cross_span, amrex::Real small) noexcept
{
    const amrex::Real b = cross_span ? amrex::max(binarize(t(i,j,k), cross_span), binarize(t(i-io,j-jo,k-ko), cross_span))
                               : unsnapped_blank(t, tf, i, j, k, io, jo, ko);
    return (b < small) ? amrex::Real(zero) : b;
}

struct HorizFaceBlank {
    amrex::Real t, below, above, lo, hi, raw;
    bool normal;
};

template <int dir>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
HorizFaceBlank sample_horiz_plane (const amrex::Array4<const amrex::Real>& t, const amrex::Array4<const amrex::Real>& tf,
                      int i, int j, int k, int klo, bool cross_span, amrex::Real small) noexcept
{
    static_assert(dir == 0 || dir == 1, "sample_horiz_plane: x- or y-faces only");
    constexpr int io = (dir == 0) ? 1 : 0;
    constexpr int jo = (dir == 1) ? 1 : 0;
    HorizFaceBlank f;
    f.t      = face_blank_value(t, tf, i, j, k, io, jo, 0, cross_span, small);
    f.below  = (k == klo) ? amrex::Real(zero) : face_blank_value(t, tf, i, j, k-1, io, jo, 0, cross_span, small);
    f.above  = face_blank_value(t, tf, i, j, k+1, io, jo, 0, cross_span, small);
    f.lo     = (dir == 0) ? face_blank_value(t, tf, i, j-1, k, io, jo, 0, cross_span, small)
                          : face_blank_value(t, tf, i-1, j, k, io, jo, 0, cross_span, small);
    f.hi     = (dir == 0) ? face_blank_value(t, tf, i, j+1, k, io, jo, 0, cross_span, small)
                          : face_blank_value(t, tf, i+1, j, k, io, jo, 0, cross_span, small);
    f.raw    = unsnapped_blank(t, tf, i, j, k, io, jo, 0);
    f.normal = cross_span && (binarize(t(i,j,k), cross_span) != binarize(t(i-io,j-jo,k), cross_span));
    return f;
}

struct VertFaceBlank {
    amrex::Real t, above, y_low, v_drift, x_low, u_drift, raw;
    bool normal;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
VertFaceBlank sample_vert_plane (const amrex::Array4<const amrex::Real>& t, const amrex::Array4<const amrex::Real>& tf,
                    int i, int j, int k, bool cross_span, amrex::Real small) noexcept
{
    VertFaceBlank f;
    f.t      = face_blank_value(t, tf, i, j, k,   0, 0, 1, cross_span, small);
    f.above  = face_blank_value(t, tf, i, j, k+1, 0, 0, 1, cross_span, small);
    f.y_low  = face_blank_value(t, tf, i, j-1, k, 0, 0, 1, cross_span, small);
    f.v_drift  = face_blank_value(t, tf, i, j+1, k, 0, 0, 1, cross_span, small);
    f.x_low   = face_blank_value(t, tf, i-1, j, k, 0, 0, 1, cross_span, small);
    f.u_drift   = face_blank_value(t, tf, i+1, j, k, 0, 0, 1, cross_span, small);
    f.raw    = unsnapped_blank(t, tf, i, j, k, 0, 0, 1);
    f.normal = cross_span && (binarize(t(i,j,k), cross_span) != binarize(t(i,j,k-1), cross_span));
    return f;
}

struct HorizWeightSet {
    amrex::Real roof, lo, hi, wall, side, interior;
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real most () const noexcept { return roof + lo + hi; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real linear (amrex::Real t) const noexcept { return (wall + side) * t + interior; }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
HorizWeightSet compute_horiz_weights (amrex::Real t, amrex::Real below, amrex::Real above,
                        amrex::Real lo, amrex::Real hi,
                        bool is_perp_face, bool use_monin_obukhov, bool cross_span) noexcept
{
    HorizWeightSet m{};
    m.roof = (!is_perp_face && t > zero && (cross_span ? t <= below : t < below) && above == zero && use_monin_obukhov) ? one : zero;
    m.lo   = (!is_perp_face && t > zero && t <= hi && lo == zero && use_monin_obukhov) ? one : zero;
    m.hi   = (!is_perp_face && t > zero && t <= lo && hi == zero && use_monin_obukhov) ? one : zero;
    m.wall = (t > zero && t < one && !use_monin_obukhov) ? one : zero;
    m.side = (t > zero && t < one && use_monin_obukhov && m.most() == zero) ? one : zero;
    m.interior = (t == one && !(cross_span && m.most() > zero)) ? one : zero;
    return m;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
HorizWeightSet compute_horiz_weights (const HorizFaceBlank& f, bool use_monin_obukhov, bool cross_span) noexcept
{
    return compute_horiz_weights(f.t, f.below, f.above, f.lo, f.hi, f.normal, use_monin_obukhov, cross_span);
}

struct VertWeightSet {
    amrex::Real y_low, v_drift, x_low, u_drift, wall, roof, interior;
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real most () const noexcept { return y_low + v_drift + x_low + u_drift; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real linear (amrex::Real t) const noexcept { return (wall + roof) * t + interior; }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
VertWeightSet compute_vert_weights (amrex::Real t, amrex::Real above,
                      amrex::Real y_low, amrex::Real v_drift, amrex::Real x_low, amrex::Real u_drift,
                      bool over_terrain, bool is_perp_face, bool use_monin_obukhov, bool cross_span) noexcept
{
    VertWeightSet m{};
    m.y_low = (!is_perp_face && t > zero && t <= v_drift && y_low == zero && use_monin_obukhov && over_terrain) ? one : zero;
    m.v_drift = (!is_perp_face && t > zero && t <= y_low && v_drift == zero && use_monin_obukhov && over_terrain) ? one : zero;
    m.x_low  = (!is_perp_face && t > zero && t <= u_drift  && x_low  == zero && use_monin_obukhov && over_terrain) ? one : zero;
    m.u_drift  = (!is_perp_face && t > zero && t <= x_low  && u_drift  == zero && use_monin_obukhov && over_terrain) ? one : zero;
    m.wall  = (t > zero && t < one && !use_monin_obukhov) ? one : zero;
    m.roof  = (!is_perp_face && t > zero && above == zero && use_monin_obukhov) ? one : zero;
    m.interior = (t == one && !(cross_span && (m.most() + m.roof) > zero)) ? one : zero;
    return m;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
VertWeightSet compute_vert_weights (const VertFaceBlank& f, bool over_terrain, bool use_monin_obukhov, bool cross_span) noexcept
{
    return compute_vert_weights(f.t, f.above, f.y_low, f.v_drift, f.x_low, f.u_drift, over_terrain, f.normal, use_monin_obukhov, cross_span);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real implicit_blend (amrex::Real linear, amrex::Real raw) noexcept
{
    return (raw == one) ? amrex::Real(one) : linear;
}

}

#endif
