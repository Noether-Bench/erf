#ifndef ATMSIM_READ_FROM_MESOINPUT_H_
#define ATMSIM_READ_FROM_MESOINPUT_H_

#include <AMReX_Box.H>
#include <AMReX_IntVect.H>
#include <AMReX_Vector.H>

#include <string>

namespace atmsim_mesoinput {

inline amrex::IntVect
native_to_atmsim_shift (const amrex::Box& atmsim_native_box,
                   const amrex::Box& native_subdomain)
{
    amrex::IntVect shift(0);
    shift[0] = atmsim_native_box.smallEnd(0) - native_subdomain.smallEnd(0);
    shift[1] = atmsim_native_box.smallEnd(1) - native_subdomain.smallEnd(1);
    return shift;
}

inline amrex::Box
native_box_to_atmsim (amrex::Box native_box, const amrex::IntVect& shift)
{
    native_box.shift(shift);
    return native_box;
}

inline amrex::Box
compute_fill_region (const amrex::Box& gbx,
                    const amrex::Box& vbx,
                    const amrex::Box& sub_region_box)
{
    amrex::Box vbx2d(vbx);
    amrex::Box subdomain_box_2d(sub_region_box);
    vbx2d.setRange(2, 0);
    subdomain_box_2d.setRange(2, 0);
    if (!(vbx2d & subdomain_box_2d).ok()) {
        return amrex::Box();
    }

    amrex::Box fill_region_box = gbx;
    for (int d = 0; d < 2; ++d) {
        if (vbx.smallEnd(d) < sub_region_box.smallEnd(d)) {
            fill_region_box.setSmall(d, amrex::max(fill_region_box.smallEnd(d), sub_region_box.smallEnd(d)));
        }
        if (vbx.bigEnd(d) > sub_region_box.bigEnd(d)) {
            fill_region_box.setBig(d, amrex::min(fill_region_box.bigEnd(d), sub_region_box.bigEnd(d)));
        }
    }
    return fill_region_box;
}

}


#endif
