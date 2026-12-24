#include "ATMSIM.H"
#include "ATMSIM_Utils.H"

#include <AMReX_MLMG.H>
#include <AMReX_MLPoisson.H>

using namespace amrex;

void ATMSIM::ApplyPhiBoundary (int lev, MultiFab& phi, const Box& subdomain, bool terr_extrap_flag)
{
    BL_PROFILE("ATMSIM::ApplyPhiBoundary()");

    auto const piece_lo_idx = lbound(subdomain);
    auto const piece_hi_idx = ubound(subdomain);

    auto const dom_lo = lbound(geom[lev].Domain());
    auto const dom_hi = ubound(geom[lev].Domain());

    const bool use_z_ghost_fill = terr_extrap_flag && (piece_hi_idx.z > piece_lo_idx.z);

    phi.setBndry(Real(1.e25));
    phi.FillBoundary(geom[lev].periodicity());

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(phi,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Array4<Real> const& phi_view  = phi.array(mfi);
        Box const& bx    = mfi.tilebox();
        auto const region_lo = lbound(bx);
        auto const region_hi = ubound(bx);

        auto domain_face_cond_xlo = side_bc_kind[Orientation(0,Orientation::low)];
        auto domain_face_cond_xhi = side_bc_kind[Orientation(0,Orientation::high)];
        auto domain_face_cond_ylo = side_bc_kind[Orientation(1,Orientation::low)];
        auto domain_face_cond_yhi = side_bc_kind[Orientation(1,Orientation::high)];
        auto domain_face_cond_zhi = side_bc_kind[Orientation(2,Orientation::high)];

        if ( (region_lo.x == dom_lo.x) && (domain_face_cond_xlo == "Outflow" || domain_face_cond_xlo == "Open") && !solveConfig.use_file_driven_bcs) {
            ParallelFor(makeSlab(bx,0,dom_lo.x), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i-1,j,k) = -phi_view(i,j,k);
            });
        } else if (region_lo.x == piece_lo_idx.x) {
            ParallelFor(makeSlab(bx,0,piece_lo_idx.x), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i-1,j,k) = phi_view(i,j,k);
            });
        }

        if ( (region_hi.x == dom_hi.x) && (domain_face_cond_xhi == "Outflow" || domain_face_cond_xhi == "Open") && !solveConfig.use_file_driven_bcs) {
            ParallelFor(makeSlab(bx,0,dom_hi.x), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i+1,j,k) = -phi_view(i,j,k);
            });
        } else if (region_hi.x == piece_hi_idx.x) {
            ParallelFor(makeSlab(bx,0,piece_hi_idx.x), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i+1,j,k) = phi_view(i,j,k);
            });
        }

        if ( (region_lo.y == dom_lo.y) && (domain_face_cond_ylo == "Outflow" || domain_face_cond_ylo == "Open") && !solveConfig.use_file_driven_bcs) {
            ParallelFor(makeSlab(bx,1,dom_lo.y), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i,j-1,k) = -phi_view(i,j,k);
            });
        } else if (region_lo.y == piece_lo_idx.y) {
            ParallelFor(makeSlab(bx,1,piece_lo_idx.y), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i,j-1,k) = phi_view(i,j,k);
            });
        }

        if ( (region_hi.y == dom_hi.y) && (domain_face_cond_yhi == "Outflow" || domain_face_cond_yhi == "Open") && !solveConfig.use_file_driven_bcs) {
            ParallelFor(makeSlab(bx,1,dom_hi.y), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i,j+1,k) = -phi_view(i,j,k);
            });
        } else if (region_hi.y == piece_hi_idx.y) {
            ParallelFor(makeSlab(bx,1,piece_hi_idx.y), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                phi_view(i,j+1,k) = phi_view(i,j,k);
            });
        }

        const bool flip_sign_xlo = (region_lo.x == dom_lo.x) && (domain_face_cond_xlo == "Outflow" || domain_face_cond_xlo == "Open") && !solveConfig.use_file_driven_bcs;
        const bool flip_sign_xhi = (region_hi.x == dom_hi.x) && (domain_face_cond_xhi == "Outflow" || domain_face_cond_xhi == "Open") && !solveConfig.use_file_driven_bcs;
        const bool flip_sign_ylo = (region_lo.y == dom_lo.y) && (domain_face_cond_ylo == "Outflow" || domain_face_cond_ylo == "Open") && !solveConfig.use_file_driven_bcs;
        const bool flip_sign_yhi = (region_hi.y == dom_hi.y) && (domain_face_cond_yhi == "Outflow" || domain_face_cond_yhi == "Open") && !solveConfig.use_file_driven_bcs;
        const bool flip_sign_zhi = (region_hi.z == dom_hi.z) && (domain_face_cond_zhi == "Outflow" || domain_face_cond_zhi == "Open");

        if (use_z_ghost_fill) {
            for (int side = 0; side < 2; ++side) {
                const bool on_minus_face = (side == 0);
                if ( on_minus_face && (region_lo.z != piece_lo_idx.z)) { continue; }
                if (!on_minus_face && (region_hi.z != piece_hi_idx.z) && !flip_sign_zhi) { continue; }
                const int kb = on_minus_face ? piece_lo_idx.z : region_hi.z;
                const int dk = on_minus_face ? -1 : 1;
                if (!on_minus_face && flip_sign_zhi) {
                    ParallelFor(makeSlab(bx,2,kb), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        phi_view(i,j,k+dk) = -phi_view(i,j,k);
                    });
                } else {
                    ParallelFor(makeSlab(bx,2,kb), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        phi_view(i,j,k+dk) = Real(2.0)*phi_view(i,j,k) - phi_view(i,j,k-dk);
                    });
                }
                const int kg = kb + dk;
                Box strip_x(bx); strip_x.setSmall(2,kg); strip_x.setBig(2,kg);
                Box strip_y(strip_x);
                if (flip_sign_xlo || region_lo.x == piece_lo_idx.x) {
                    const Real sgn = flip_sign_xlo ? -one : one;
                    ParallelFor(makeSlab(strip_x,0,region_lo.x), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        phi_view(i-1,j,k) = sgn*phi_view(i,j,k);
                    });
                    strip_y.growLo(0,1);
                }
                if (flip_sign_xhi || region_hi.x == piece_hi_idx.x) {
                    const Real sgn = flip_sign_xhi ? -one : one;
                    ParallelFor(makeSlab(strip_x,0,region_hi.x), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        phi_view(i+1,j,k) = sgn*phi_view(i,j,k);
                    });
                    strip_y.growHi(0,1);
                }
                if (flip_sign_ylo || region_lo.y == piece_lo_idx.y) {
                    const Real sgn = flip_sign_ylo ? -one : one;
                    ParallelFor(makeSlab(strip_y,1,region_lo.y), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        phi_view(i,j-1,k) = sgn*phi_view(i,j,k);
                    });
                }
                if (flip_sign_yhi || region_hi.y == piece_hi_idx.y) {
                    const Real sgn = flip_sign_yhi ? -one : one;
                    ParallelFor(makeSlab(strip_y,1,region_hi.y), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        phi_view(i,j+1,k) = sgn*phi_view(i,j,k);
                    });
                }
            }
        } else {
            Box zbx(bx); zbx.grow(0,1); zbx.grow(1,1);
            if (region_lo.z == piece_lo_idx.z) {
                ParallelFor(makeSlab(zbx,2,piece_lo_idx.z), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    phi_view(i,j,k-1) = phi_view(i,j,k);
                });
            }

            if (flip_sign_zhi) {
                ParallelFor(makeSlab(bx,2,dom_hi.z), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    phi_view(i,j,k+1) = -phi_view(i,j,k);
                });
            } else if (region_hi.z == piece_hi_idx.z) {
                ParallelFor(makeSlab(bx,2,piece_hi_idx.z), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    phi_view(i,j,k+1) = phi_view(i,j,k);
                });
            }
        }
    }

    phi.FillBoundary(geom[lev].periodicity());
}
