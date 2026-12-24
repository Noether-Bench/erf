#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <ATMSIM_Utils.H>

using namespace amrex;


void
VelocityFromMomentum (MultiFab& xvel, MultiFab& yvel, MultiFab& zvel,
                    const MultiFab& density,
                    const MultiFab& x_momentum_in, const MultiFab& y_momentum_in, const MultiFab& z_momentum_in,
                    const Box& domain,
                    const Vector<BCRec>& domain_bc_list_h,
                    const MultiFab* cell_vol_frac,
                    const std::array<const MultiFab*,2>& cut_face_sides
) {
    BL_PROFILE_VAR("VelocityFromMomentum()",VelocityFromMomentum);
    for (int dir = 0; dir < 2; ++dir) {
        AMREX_ALWAYS_ASSERT(!cut_face_sides[dir] ||
                            (cut_face_sides[dir]->DistributionMap() == density.DistributionMap() &&
                             cut_face_sides[dir]->boxArray().CellEqual(density.boxArray())));
    }

    const BCRec* bc_host_ptr = domain_bc_list_h.data();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(density,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.tilebox();

        const Box& tbx = surroundingNodes(bx,0);
        const Box& tby = surroundingNodes(bx,1);
        const Box& tbz = surroundingNodes(bx,2);

        const Array4<const Real>& mass_density_arr = density.array(mfi);

        Array4<Real const> const& x_mom_view = x_momentum_in.const_array(mfi);
        Array4<Real const> const& y_mom_view = y_momentum_in.const_array(mfi);
        Array4<Real const> const& z_mom_view = z_momentum_in.const_array(mfi);

        const Array4<Real>& velx = xvel.array(mfi);
        const Array4<Real>& vely = yvel.array(mfi);
        const Array4<Real>& velz = zvel.array(mfi);

        if (cell_vol_frac==nullptr) {
            ParallelFor(tbx, tby, tbz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                velx(i,j,k) = x_mom_view(i,j,k) * two / (mass_density_arr(i,j,k,ConsDensity_comp) + mass_density_arr(i-1,j,k,ConsDensity_comp));
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                vely(i,j,k) = y_mom_view(i,j,k) * two / (mass_density_arr(i,j,k,ConsDensity_comp) + mass_density_arr(i,j-1,k,ConsDensity_comp));
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                velz(i,j,k) = z_mom_view(i,j,k) * two / (mass_density_arr(i,j,k,ConsDensity_comp) + mass_density_arr(i,j,k-1,ConsDensity_comp));
            });
        } else {
            const Array4<const Real>& volume_fraction_arr = cell_vol_frac->const_array(mfi);

            ParallelFor(tbx, tby, tbz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real fraction_i = volume_fraction_arr(i,j,k);
                Real fraction_im1 = volume_fraction_arr(i-1,j,k);
                Real fraction_sum = fraction_i + fraction_im1;
                if (fraction_sum > zero) {
                    Real rho = (fraction_i > zero ? fraction_i * mass_density_arr(i,j,k,ConsDensity_comp) : zero)
                             + (fraction_im1 > zero ? fraction_im1 * mass_density_arr(i-1,j,k,ConsDensity_comp) : zero);
                    rho /= fraction_sum;
                    velx(i,j,k) = x_mom_view(i,j,k) / rho;
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real fraction_j = volume_fraction_arr(i,j,k);
                Real fraction_jm1 = volume_fraction_arr(i,j-1,k);
                Real fraction_sum = fraction_j + fraction_jm1;
                if (fraction_sum > zero) {
                    Real rho = (fraction_j > zero ? fraction_j * mass_density_arr(i,j,k,ConsDensity_comp) : zero)
                             + (fraction_jm1 > zero ? fraction_jm1 * mass_density_arr(i,j-1,k,ConsDensity_comp) : zero);
                    rho /= fraction_sum;
                    vely(i,j,k) = y_mom_view(i,j,k) / rho;
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real fraction_k = volume_fraction_arr(i,j,k);
                Real fraction_km1 = volume_fraction_arr(i,j,k-1);
                Real fraction_sum = fraction_k + fraction_km1;
                if (fraction_sum > zero) {
                    Real rho = (fraction_k > zero ? fraction_k * mass_density_arr(i,j,k,ConsDensity_comp) : zero)
                             + (fraction_km1 > zero ? fraction_km1 * mass_density_arr(i,j,k-1,ConsDensity_comp) : zero);
                    rho /= fraction_sum;
                    velz(i,j,k) = z_mom_view(i,j,k) / rho;
                }
            });
        }

        for (int dir = 0; dir < 2; ++dir) {
            if (!cut_face_sides[dir]) { continue; }
            const Array4<const Real>& side = cut_face_sides[dir]->const_array(mfi);
            const Box fbx = ((dir == 0) ? tbx : tby) & cut_face_sides[dir]->fabbox(mfi.index());
            const Array4<const Real>& mom  = (dir == 0) ? x_mom_view : y_mom_view;
            const Array4<      Real>& vel  = (dir == 0) ? velx : vely;
            const IntVect e = IntVect::TheDimensionVector(dir);
            ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const IntVect iv(i,j,k);
                if (side(iv,1) > half_value) {
                    vel(iv) = mom(iv) / mass_density_arr(iv,ConsDensity_comp);
                } else if (side(iv,1) < -half_value) {
                    vel(iv) = mom(iv) / mass_density_arr(iv-e,ConsDensity_comp);
                }
            });
        }

        if (bx.smallEnd(0) == domain.smallEnd(0)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tbx,0,domain.smallEnd(0)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    velx(i,j,k) = x_mom_view(i,j,k) / mass_density_arr(i-1,j,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tbx,0,domain.smallEnd(0)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (x_mom_view(i,j,k) >= zero) {
                        velx(i,j,k) = x_mom_view(i,j,k) / mass_density_arr(i-1,j,k,ConsDensity_comp);
                    }
                });
            }
        }

        if (bx.bigEnd(0) == domain.bigEnd(0)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tbx,0,domain.bigEnd(0)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    velx(i,j,k) = x_mom_view(i,j,k) / mass_density_arr(i,j,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tbx,0,domain.bigEnd(0)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (x_mom_view(i,j,k) <= zero) {
                        velx(i,j,k) = x_mom_view(i,j,k) / mass_density_arr(i,j,k,ConsDensity_comp);
                    }
                });
            }
        }

        if (bx.smallEnd(1) == domain.smallEnd(1)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tby,1,domain.smallEnd(1)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    vely(i,j,k) = y_mom_view(i,j,k) / mass_density_arr(i,j-1,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tby,1,domain.smallEnd(1)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (y_mom_view(i,j,k) >= zero) {
                        vely(i,j,k) = y_mom_view(i,j,k) / mass_density_arr(i,j-1,k,ConsDensity_comp);
                    }
                });
            }
        }

        if (bx.bigEnd(1) == domain.bigEnd(1)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tby,1,domain.bigEnd(1)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    vely(i,j,k) = y_mom_view(i,j,k) / mass_density_arr(i,j,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tby,1,domain.bigEnd(1)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (y_mom_view(i,j,k) <= zero) {
                        vely(i,j,k) = y_mom_view(i,j,k) / mass_density_arr(i,j,k,ConsDensity_comp);
                    }
                });
            }
        }
    }
}
