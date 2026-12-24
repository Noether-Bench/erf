
#ifndef ATMSIM_SETTLINGFLUX_H
#define ATMSIM_SETTLINGFLUX_H

#include <memory>

#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

struct SettlingFlux
{
    std::shared_ptr<amrex::MultiFab> down;
    amrex::Vector<int> conserved_comp;
    amrex::Real dt = 0.0;

    void define (const amrex::BoxArray& cell_center_grids, const amrex::DistributionMapping& dm,
                 const amrex::Vector<int>& conserved_comp_ids)
    {
        conserved_comp = conserved_comp_ids;
        down = std::make_shared<amrex::MultiFab>(amrex::convert(cell_center_grids, amrex::IntVect(0,0,1)), dm,
                                                 static_cast<int>(conserved_comp.size()), 0);
        down->setVal(0.0);
        dt = 0.0;
    }

    [[nodiscard]] int sedim_comp_total () const { return static_cast<int>(conserved_comp.size()); }

    void reset (amrex::Real a_step_size)
    {
        if (down) { down->setVal(0.0); }
        dt = a_step_size;
    }
};

template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void
settling_add_column_sums (const amrex::Array4<amrex::Real>& sed, int n,
                               int i, int j, int klo, int khi, amrex::Real sign, F&& w) noexcept
{
    amrex::Real sum = 0.0;
    for (int k = khi; k >= klo; --k) {
        sum += w(k);
        sed(i,j,k,n) += sign * sum;
    }
}

inline bool
settling_needs_z_ghost_fill (const amrex::BoxArray& ba, int zbox_lo, int zbox_hi)
{
    for (int ib = 0; ib < ba.size(); ++ib) {
        if (ba[ib].smallEnd(2) > zbox_lo || ba[ib].bigEnd(2) < zbox_hi) { return true; }
    }
    return false;
}

#endif
