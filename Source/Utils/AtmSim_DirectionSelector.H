
#ifndef ATMSIM_AxisSelector_H
#define ATMSIM_AxisSelector_H

#include "AMReX_Box.H"
#include "AMReX_Gpu.H"


template <int Index>
struct AxisSelector
{
   [[nodiscard]] int selectIndex (int i, int j, int k) const;
};

template <>
struct AxisSelector<0>
{
    [[nodiscard]] AMREX_GPU_HOST_DEVICE static int selectIndex (int i, int, int) { return i; }
};

template <>
struct AxisSelector<1>
{
    [[nodiscard]] AMREX_GPU_HOST_DEVICE static int selectIndex (int, int j, int) { return j; }
};

template <>
struct AxisSelector<2>
{
    [[nodiscard]] AMREX_GPU_HOST_DEVICE static int selectIndex (int, int, int k) { return k; }
};

using AxisX = AxisSelector<0>;
using AxisY = AxisSelector<1>;
using AxisZ = AxisSelector<2>;


template <typename AxisKind>
AMREX_GPU_HOST_DEVICE amrex::Box
XyPlaneBox (const amrex::Box& bx, const amrex::IntVect& iv)
{
    amrex::IntVect sheet_lo, sheet_hi;

    if (std::is_same<AxisKind, AxisX>::value) {
        sheet_lo = {iv[0], bx.smallEnd(1), bx.smallEnd(2)};
        sheet_hi = {iv[0], bx.bigEnd(1)  , bx.bigEnd(2)  };
    } else if (std::is_same<AxisKind, AxisY>::value) {
        sheet_lo = {bx.smallEnd(0), iv[1], bx.smallEnd(2)};
        sheet_hi = {bx.bigEnd(0)  , iv[1], bx.bigEnd(2)  };
    } else {
        sheet_lo = {bx.smallEnd(0), bx.smallEnd(1), iv[2]};
        sheet_hi = {bx.bigEnd(0)  , bx.bigEnd(1)  , iv[2]};
    }

    amrex::Box pbx(sheet_lo, sheet_hi, bx.type());

    return pbx;
}


template <typename AxisKind>
AMREX_GPU_HOST_DEVICE amrex::Box
LineBox (const amrex::Box& bx, const amrex::IntVect& iv)
{
    amrex::IntVect span_lo, span_hi;

    if (std::is_same<AxisKind, AxisX>::value) {
        span_lo = {bx.smallEnd(0), iv[1], iv[2]};
        span_hi = {bx.bigEnd(0), iv[1], iv[2]};
    } else if (std::is_same<AxisKind, AxisY>::value) {
        span_lo = {iv[0], bx.smallEnd(1), iv[2]};
        span_hi = {iv[0], bx.bigEnd(1), iv[2]};
    } else {
        span_lo = {iv[0], iv[1], bx.smallEnd(2)};
        span_hi = {iv[0], iv[1], bx.bigEnd(2)};
    }

    amrex::Box lbx(span_lo, span_hi, bx.type());

    return lbx;
}

#endif
