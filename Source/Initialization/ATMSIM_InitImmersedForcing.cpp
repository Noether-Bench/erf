
#include <ATMSIM.H>

using namespace amrex;

void
ATMSIM::setup_embedded_forcing (int lev)
{
    auto& state_vec_new = vars_next[lev];
    MultiFab* terrain_mask_mf = blank_mf_list[lev].get();
    MultiFab* mf_blank_xface = blank_xface_list[lev].get();
    MultiFab* mf_blank_yface = blank_yface_list[lev].get();
    MultiFab* mf_blank_zface = blank_zface_list[lev].get();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(state_vec_new[Vars::cons], TileXYOnly()); mfi.isValid(); ++mfi)
    {
        const Box &xbx = mfi.tilebox(IntVect(1,0,0));
        const Box &ybx = mfi.tilebox(IntVect(0,1,0));
        const Box &zbx = mfi.tilebox(IntVect(0,0,1));
        const Real epsilon = Real(1e-2);

        const Array4<const Real>& blank_cell_arr = terrain_mask_mf->const_array(mfi);
        const Array4<const Real>& blank_xface_arr = (mf_blank_xface) ? mf_blank_xface->const_array(mfi) :
                                                                               Array4<const Real>{};
        const Array4<const Real>& blank_yface_arr = (mf_blank_yface) ? mf_blank_yface->const_array(mfi) :
                                                                               Array4<const Real>{};
        const Array4<const Real>& blank_zface_arr = (mf_blank_zface) ? mf_blank_zface->const_array(mfi) :
                                                                               Array4<const Real>{};

        const auto &wind_u_arr = state_vec_new[Vars::xvel].array(mfi);
        const auto &wind_v_arr = state_vec_new[Vars::yvel].array(mfi);
        const auto &vert_vel_arr = state_vec_new[Vars::zvel].array(mfi);

        ParallelFor(xbx, ybx, zbx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real blank_value = (blank_xface_arr) ? blank_xface_arr(i, j, k) :
                                 half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i-1, j, k));
            if (blank_value == one) { wind_u_arr(i, j, k) = epsilon; }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real blank_value = (blank_yface_arr) ? blank_yface_arr(i, j, k) :
                                 half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i, j-1, k));
            if (blank_value == one) { wind_v_arr(i, j, k) = epsilon; }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real blank_value = (blank_zface_arr) ? blank_zface_arr(i, j, k) :
                                 half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i, j, k-1));
            if (blank_value == one) { vert_vel_arr(i, j, k) = epsilon; }
        });
    }
}
