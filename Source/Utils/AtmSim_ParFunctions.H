#ifndef ATMSIM_HeightReduce_H
#define ATMSIM_HeightReduce_H

#include <limits>
#include <memory>

#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

AMREX_FORCE_INLINE
void reduce_to_level_max (amrex::Vector<amrex::Real>& v,
                               std::unique_ptr<amrex::MultiFab>& mf,
                               const amrex::Vector<amrex::Real>& level_heights_stag)
{
    const int  nk      = static_cast<int>(v.size());
    const bool staggered_z = mf->ixType().nodeCentered(2);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(level_heights_stag.size()) >= (staggered_z ? nk : nk+1),
        "reduce_to_level_max: level_heights_stag is shorter than the column");

    constexpr amrex::Real not_covered = std::numeric_limits<amrex::Real>::lowest();

    for (int k = 0; k < nk; k++) {
        amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
        amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        for (amrex::MFIter mfi(*mf); mfi.isValid(); ++mfi) {
            amrex::Box bx = mfi.validbox();
            if (k < bx.smallEnd(2) || k > bx.bigEnd(2)) { continue; }
            bx.setSmall(2, k);
            bx.setBig(2, k);
            const amrex::Array4<amrex::Real const> a = mf->const_array(mfi);
            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept -> ReduceTuple
            {
                return { a(i,j,kk) };
            });
        }
        v[k] = amrex::get<0>(reduce_data.value(reduce_op));
    }
    amrex::ParallelDescriptor::ReduceRealMax(v.data(), nk);

    for (int k = 0; k < nk; k++) {
        if (v[k] == not_covered) {
            v[k] = staggered_z ? level_heights_stag[k]
                           : amrex::Real(0.5) * (level_heights_stag[k] + level_heights_stag[k+1]);
        }
    }
}

#endif
