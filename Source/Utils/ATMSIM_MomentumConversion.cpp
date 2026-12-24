#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <ATMSIM_Utils.H>
#include <AMReX_MultiFabUtil.H>

using namespace amrex;


void ComposeMomentumComps (const MultiFab& u_lsm_in,
                         const  IntVect& x_vel_grow,
                         const MultiFab& yvel_lsm_in,
                         const  IntVect& y_vel_grow,
                         const MultiFab& z_velocity_in,
                         const  IntVect& z_vel_grow,
                         const MultiFab& density,
                         MultiFab& xmom, MultiFab& ymom, MultiFab& zmom,
                         const Box& domain,
                         const Vector<BCRec>& domain_bc_list_h,
                         const MultiFab* cell_vol_frac,
                         const std::array<const MultiFab*,2>& cut_face_sides
) {
    BL_PROFILE_VAR("ComposeMomentumComps()",ComposeMomentumComps);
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
        const Box& bx = mfi.tilebox();
        Box tbx, tby, tbz;

        tbx = mfi.tilebox(IntVect(1,0,0),x_vel_grow);
        tby = mfi.tilebox(IntVect(0,1,0),y_vel_grow);
        tbz = mfi.tilebox(IntVect(0,0,1),z_vel_grow);

        if (bc_host_ptr[BoundaryFieldIds::z_vel_bc].lo(2) != AtmSimBCType::int_dir && tbz.smallEnd(2) < domain.smallEnd(2)) {
            tbz.setSmall(2,domain.smallEnd(2));
        }
        if (bc_host_ptr[BoundaryFieldIds::z_vel_bc].hi(2) != AtmSimBCType::int_dir && tbz.bigEnd(2) > domain.bigEnd(2)+1) {
            tbz.setBig(2,domain.bigEnd(2)+1);
        }

        const Array4<const Real>& mass_density_arr = density.array(mfi);

        Array4<Real> const& x_mom_view = xmom.array(mfi);
        Array4<Real> const& y_mom_view = ymom.array(mfi);
        Array4<Real> const& z_mom_view = zmom.array(mfi);

        const Array4<Real const>& velx = u_lsm_in.const_array(mfi);
        const Array4<Real const>& vely = yvel_lsm_in.const_array(mfi);
        const Array4<Real const>& velz = z_velocity_in.const_array(mfi);


        if (cell_vol_frac==nullptr) {
            ParallelFor(tbx, tby, tbz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                x_mom_view(i,j,k) = velx(i,j,k) * half_value * (mass_density_arr(i,j,k,ConsDensity_comp) + mass_density_arr(i-1,j,k,ConsDensity_comp));
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                y_mom_view(i,j,k) = vely(i,j,k) * half_value * (mass_density_arr(i,j,k,ConsDensity_comp) + mass_density_arr(i,j-1,k,ConsDensity_comp));
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                z_mom_view(i,j,k) = velz(i,j,k) * half_value * (mass_density_arr(i,j,k,ConsDensity_comp) + mass_density_arr(i,j,k-1,ConsDensity_comp));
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
                    x_mom_view(i,j,k) = velx(i,j,k) * rho;
                } else {
                    x_mom_view(i,j,k) = zero;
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
                    y_mom_view(i,j,k) = vely(i,j,k) * rho;
                } else {
                    y_mom_view(i,j,k) = zero;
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
                    z_mom_view(i,j,k) = velz(i,j,k) * rho;
                } else {
                    z_mom_view(i,j,k) = zero;
                }
            });
        }

        for (int dir = 0; dir < 2; ++dir) {
            if (!cut_face_sides[dir]) { continue; }
            const Array4<const Real>& side = cut_face_sides[dir]->const_array(mfi);
            const Box fbx = ((dir == 0) ? tbx : tby) & cut_face_sides[dir]->fabbox(mfi.index());
            const Array4<      Real>& mom  = (dir == 0) ? x_mom_view : y_mom_view;
            const Array4<const Real>& vel  = (dir == 0) ? velx : vely;
            const IntVect e = IntVect::TheDimensionVector(dir);
            ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const IntVect iv(i,j,k);
                if (side(iv,1) > half_value) {
                    mom(iv) = vel(iv) * mass_density_arr(iv,ConsDensity_comp);
                } else if (side(iv,1) < -half_value) {
                    mom(iv) = vel(iv) * mass_density_arr(iv-e,ConsDensity_comp);
                }
            });
        }

        if (bx.smallEnd(0) == domain.smallEnd(0)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tbx,0,domain.smallEnd(0)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    x_mom_view(i,j,k) = velx(i,j,k) * mass_density_arr(i-1,j,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tbx,0,domain.smallEnd(0)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (velx(i,j,k) >= zero) {
                        x_mom_view(i,j,k) = velx(i,j,k) * mass_density_arr(i-1,j,k,ConsDensity_comp);
                    }
                });
            }
        }

        if (bx.bigEnd(0) == domain.bigEnd(0)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tbx,0,domain.bigEnd(0)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    x_mom_view(i,j,k) = velx(i,j,k) * mass_density_arr(i,j,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tbx,0,domain.bigEnd(0)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (velx(i,j,k) <= zero) {
                        x_mom_view(i,j,k) = velx(i,j,k) * mass_density_arr(i,j,k,ConsDensity_comp);
                    }
                });
            }
        }

        if (bx.smallEnd(1) == domain.smallEnd(1)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tby,1,domain.smallEnd(1)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    y_mom_view(i,j,k) = vely(i,j,k) * mass_density_arr(i,j-1,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tby,1,domain.smallEnd(1)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (vely(i,j,k) >= zero) {
                        y_mom_view(i,j,k) = vely(i,j,k) * mass_density_arr(i,j-1,k,ConsDensity_comp);
                    }
                });
            }
        }

        if (bx.bigEnd(1) == domain.bigEnd(1)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tby,1,domain.bigEnd(1)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    y_mom_view(i,j,k) = vely(i,j,k) * mass_density_arr(i,j,k,ConsDensity_comp);
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tby,1,domain.bigEnd(1)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (vely(i,j,k) <= zero) {
                        y_mom_view(i,j,k) = vely(i,j,k) * mass_density_arr(i,j,k,ConsDensity_comp);
                    }
                });
            }
        }

        if (bx.bigEnd(2) == domain.bigEnd(2))
        {
            if (bc_host_ptr[BoundaryFieldIds::x_vel_bc].hi(2) != AtmSimBCType::ext_dir &&
                bc_host_ptr[BoundaryFieldIds::x_vel_bc].hi(2) != AtmSimBCType::int_dir) {
                ParallelFor(makeSlab(tbx,2,domain.bigEnd(2)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    x_mom_view(i,j,k) = x_mom_view(i,j,k-1);
                });
            }

            if (bc_host_ptr[BoundaryFieldIds::y_vel_bc].hi(2) != AtmSimBCType::ext_dir &&
                bc_host_ptr[BoundaryFieldIds::y_vel_bc].hi(2) != AtmSimBCType::int_dir) {
                ParallelFor(makeSlab(tby,2,domain.bigEnd(2)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    y_mom_view(i,j,k) = y_mom_view(i,j,k-1);
                });
            }
        }
    }
}
