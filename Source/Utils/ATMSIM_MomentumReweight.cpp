#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <ATMSIM_Utils.H>
#include <AtmSim_AdvectionSrcForScalars.H>

using namespace amrex;


void
BuildProjectionFields (const MultiFab& rho_denom, const MultiFab& rho_numer,
                      MultiFab& xmom, MultiFab& ymom, MultiFab& zmom,
                      const Box& domain, const Vector<BCRec>& domain_bc_list_h)
{
    BL_PROFILE_VAR("BuildProjectionFields()",reweightMomProfile);

    const BCRec* bc_host_ptr = domain_bc_list_h.data();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(rho_denom,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.tilebox();

        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);
        Box tbz = mfi.nodaltilebox(2);

        if ( (bx.smallEnd(0) == domain.smallEnd(0)) &&
             ( (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir) ||
               (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware) ) )
        {
            tbx.growLo(0,-1);
        }
        if ( (bx.bigEnd(0) == domain.bigEnd(0)) &&
             ( (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir) ||
               (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware) ) )
        {
            tbx.growHi(0,-1);
        }
        if ( (bx.smallEnd(1) == domain.smallEnd(1)) &&
             ( (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir) ||
               (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware) ) )
        {
            tby.growLo(1,-1);
        }
        if ( (bx.bigEnd(1) == domain.bigEnd(1)) &&
             ( (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir) ||
               (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware) ) )
        {
            tby.growHi(1,-1);
        }

        const Array4<const Real>& rho_denom_arr = rho_denom.const_array(mfi);
        const Array4<const Real>& rho_numer_arr = rho_numer.const_array(mfi);

        Array4<Real> const& x_mom_view = xmom.array(mfi);
        Array4<Real> const& y_mom_view = ymom.array(mfi);
        Array4<Real> const& z_mom_view = zmom.array(mfi);

        ParallelFor(tbx, tby, tbz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            x_mom_view(i,j,k) *= ( rho_numer_arr(i,j,k,ConsDensity_comp) + rho_numer_arr(i-1,j,k,ConsDensity_comp) )
                         / ( rho_denom_arr(i,j,k,ConsDensity_comp) + rho_denom_arr(i-1,j,k,ConsDensity_comp) );

        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            y_mom_view(i,j,k) *= ( rho_numer_arr(i,j,k,ConsDensity_comp) + rho_numer_arr(i,j-1,k,ConsDensity_comp) )
                         / ( rho_denom_arr(i,j,k,ConsDensity_comp) + rho_denom_arr(i,j-1,k,ConsDensity_comp) );
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            z_mom_view(i,j,k) *= ( rho_numer_arr(i,j,k,ConsDensity_comp) + rho_numer_arr(i,j,k-1,ConsDensity_comp) )
                         / ( rho_denom_arr(i,j,k,ConsDensity_comp) + rho_denom_arr(i,j,k-1,ConsDensity_comp) );
        });

        if (bx.smallEnd(0) == domain.smallEnd(0)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tbx,0,domain.smallEnd(0)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    x_mom_view(i,j,k) *= rho_numer_arr(i-1,j,k,ConsDensity_comp) / rho_denom_arr(i-1,j,k,ConsDensity_comp) ;
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tbx,0,domain.smallEnd(0)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (x_mom_view(i,j,k) >= zero) {
                        x_mom_view(i,j,k) *= rho_numer_arr(i-1,j,k,ConsDensity_comp) / rho_denom_arr(i-1,j,k,ConsDensity_comp) ;
                    } else {
                        x_mom_view(i,j,k) *= ( rho_numer_arr(i,j,k,ConsDensity_comp) + rho_numer_arr(i-1,j,k,ConsDensity_comp) )
                                     / ( rho_denom_arr(i,j,k,ConsDensity_comp) + rho_denom_arr(i-1,j,k,ConsDensity_comp) );
                    }
                });
            }
        }

        if (bx.bigEnd(0) == domain.bigEnd(0)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tbx,0,domain.bigEnd(0)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    x_mom_view(i,j,k) *= rho_numer_arr(i,j,k,ConsDensity_comp) / rho_denom_arr(i,j,k,ConsDensity_comp) ;
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tbx,0,domain.bigEnd(0)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (x_mom_view(i,j,k) <= zero) {
                        x_mom_view(i,j,k) *= rho_numer_arr(i,j,k,ConsDensity_comp) / rho_denom_arr(i,j,k,ConsDensity_comp) ;
                    } else {
                        x_mom_view(i,j,k) *= ( rho_numer_arr(i,j,k,ConsDensity_comp) + rho_numer_arr(i-1,j,k,ConsDensity_comp) )
                                     / ( rho_denom_arr(i,j,k,ConsDensity_comp) + rho_denom_arr(i-1,j,k,ConsDensity_comp) );
                    }
                });
            }
        }

        if (bx.smallEnd(1) == domain.smallEnd(1)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tby,1,domain.smallEnd(1)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    y_mom_view(i,j,k) *= rho_numer_arr(i,j-1,k,ConsDensity_comp) / rho_denom_arr(i,j-1,k,ConsDensity_comp) ;
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tby,1,domain.smallEnd(1)), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (y_mom_view(i,j,k) >= zero) {
                        y_mom_view(i,j,k) *= rho_numer_arr(i,j-1,k,ConsDensity_comp) / rho_denom_arr(i,j-1,k,ConsDensity_comp) ;
                    } else {
                        y_mom_view(i,j,k) *= ( rho_numer_arr(i,j,k,ConsDensity_comp) + rho_numer_arr(i,j-1,k,ConsDensity_comp) )
                                     / ( rho_denom_arr(i,j,k,ConsDensity_comp) + rho_denom_arr(i,j-1,k,ConsDensity_comp) );
                    }
                });
            }
        }

        if (bx.bigEnd(1) == domain.bigEnd(1)) {
            if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir)
            {
                ParallelFor(makeSlab(tby,1,domain.bigEnd(1)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    y_mom_view(i,j,k) *= rho_numer_arr(i,j,k,ConsDensity_comp) / rho_denom_arr(i,j,k,ConsDensity_comp) ;
                });
            }
            else if (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::ext_dir_flow_aware)
            {
                ParallelFor(makeSlab(tby,1,domain.bigEnd(1)+1), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (y_mom_view(i,j,k) <= zero) {
                        y_mom_view(i,j,k) *= rho_numer_arr(i,j,k,ConsDensity_comp) / rho_denom_arr(i,j,k,ConsDensity_comp) ;
                    } else {
                        y_mom_view(i,j,k) *= ( rho_numer_arr(i,j,k,ConsDensity_comp) + rho_numer_arr(i,j-1,k,ConsDensity_comp) )
                                     / ( rho_denom_arr(i,j,k,ConsDensity_comp) + rho_denom_arr(i,j-1,k,ConsDensity_comp) );
                    }
                });
            }
        }


    }
}

void tally_face_fluxes (
    Array<MultiFab*, AMREX_SPACEDIM>& face_velocities,
    Array<MultiFab*, AMREX_SPACEDIM>& face_areas,
    const Geometry& geom,
    Real& boundary_mass_in, Real& outflow_total)
{
    boundary_mass_in = zero, outflow_total = zero;

    const Box domain = geom.Domain();
    const auto& domlo = lbound(domain);
    const auto& domhi = ubound(domain);

    const Real* a_dx = geom.CellSize();
    const Real face_len_x = a_dx[1];
    const Real face_len_y = a_dx[0];

    IntVect ngrow = {0,0,0};

    auto const&  face_vel_x = face_velocities[0]->const_arrays();
    auto const& face_area_x = face_areas[0]->const_arrays();
    boundary_mass_in += face_len_x *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_velocities[0], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if ( (i == domlo.x   && face_vel_x[box_no](i,j,k) > zero) ||
                 (i == domhi.x+1 && face_vel_x[box_no](i,j,k) < zero) ) {
                return { std::abs(face_vel_x[box_no](i,j,k)) * face_area_x[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    outflow_total += face_len_x *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_velocities[0], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if ( (i == domlo.x   && face_vel_x[box_no](i,j,k) < zero) ||
                 (i == domhi.x+1 && face_vel_x[box_no](i,j,k) > zero) ) {
                return { std::abs(face_vel_x[box_no](i,j,k)) * face_area_x[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    auto const&  face_vel_y=  face_velocities[1]->const_arrays();
    auto const& face_area_y = face_areas[1]->const_arrays();
    boundary_mass_in += face_len_y *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_velocities[1], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if ( (j == domlo.y   && face_vel_y[box_no](i,j,k) > zero) ||
                 (j == domhi.y+1 && face_vel_y[box_no](i,j,k) < zero) ) {
                return { std::abs(face_vel_y[box_no](i,j,k)) * face_area_y[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    outflow_total += face_len_y *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_velocities[1], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if ( (j == domlo.y   && face_vel_y[box_no](i,j,k) < zero) ||
                 (j == domhi.y+1 && face_vel_y[box_no](i,j,k) > zero) ) {
                return { std::abs(face_vel_y[box_no](i,j,k)) * face_area_y[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    ParallelDescriptor::ReduceRealSum(boundary_mass_in);
    ParallelDescriptor::ReduceRealSum(outflow_total);
}

void scale_outflow_faces (
    const Geometry& geom_lev,
    Array<MultiFab*, AMREX_SPACEDIM>& face_velocities,
    const Box& domain,
    const Real outflow_scale)
{
    for (OrientationIter oit; oit != nullptr; ++oit) {
        const auto ori = oit();
        const int dir = ori.coordDir();
        const auto isLowFace = ori.isLow();
        const auto isHighFace = ori.isHigh();

        if (dir < 2) {

        const auto& vel_stack_mf = face_velocities[dir];

        int dlo = domain.smallEnd(dir);
        int dhi = domain.bigEnd(dir)+1;

        int bndry;
        if (isLowFace) {
            bndry = dlo;
        } else {
            bndry = dhi;
        }

        if (!geom_lev.isPeriodic(dir))
        {
            for (MFIter mfi(*vel_stack_mf, false); mfi.isValid(); ++mfi) {

                Box box = mfi.validbox();

                if ((isLowFace  && (box.smallEnd(dir) == dlo))
                 || (isHighFace && (box.bigEnd(dir)   == dhi))) {

                    Box bx_horiz(box); bx_horiz.setRange(dir, bndry);

                    auto cc_vel_view = vel_stack_mf->array(mfi);

                    ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        if ((isLowFace  && cc_vel_view(i,j,k) < 0)
                         || (isHighFace && cc_vel_view(i,j,k) > 0)) {
                            cc_vel_view(i,j,k) *= outflow_scale;
                        }
                    });
                }
            }
        }
      }
    }
}

void balanceInOutFlux (int  ,
    Array<MultiFab*, AMREX_SPACEDIM>& face_velocities,
    Array<MultiFab*, AMREX_SPACEDIM>& face_areas,
    const Geometry& geom)
{
    Real tiny_flux = Real(1.e-8);

    Real boundary_mass_in = zero, outflow_total = zero;

    const Box domain = geom.Domain();

    Real inflow_level = zero, outflow_level = zero;
    tally_face_fluxes(face_velocities, face_areas, geom, inflow_level, outflow_level);
    boundary_mass_in += inflow_level;
    outflow_total += outflow_level;
    amrex::Print() <<" TOTAL INFLUX / OUTFLOW " << boundary_mass_in << " " << outflow_total << std::endl;

    if ((boundary_mass_in > tiny_flux) && (outflow_total < tiny_flux)) {
        Abort("Cannot enforce solvability, no outflow from the direction dependent boundaries");
    } else if (!((boundary_mass_in < tiny_flux) && (outflow_total < tiny_flux))) {
        const Real outflow_scale = boundary_mass_in/outflow_total;
        scale_outflow_faces(geom, face_velocities, domain, outflow_scale);

    } else {
        return;
    }
}

namespace {
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real safe_ratio (Real num, Real den) noexcept
{
    return (den > zero) ? num / den : one;
}
}

void
ComputeFaceWeights (const MultiFab& rho_denom, const MultiFab& rho_numer,
                       const MultiFab& xmom, const MultiFab& ymom, const MultiFab& zmom,
                       Array<MultiFab,AMREX_SPACEDIM>& beta,
                       const Box& domain, const Vector<BCRec>& domain_bc_list_h)
{
    BL_PROFILE("ComputeFaceWeights()");

    beta[0].define(xmom.boxArray(), xmom.DistributionMap(), 1, 0, MFInfo(), xmom.Factory());
    beta[1].define(ymom.boxArray(), ymom.DistributionMap(), 1, 0, MFInfo(), ymom.Factory());
    beta[2].define(zmom.boxArray(), zmom.DistributionMap(), 1, 0, MFInfo(), zmom.Factory());

    const BCRec* bc_host_ptr = domain_bc_list_h.data();
    const int xlo = bc_host_ptr[BoundaryFieldIds::state_bc].lo(0);
    const int xhi = bc_host_ptr[BoundaryFieldIds::state_bc].hi(0);
    const int ylo = bc_host_ptr[BoundaryFieldIds::state_bc].lo(1);
    const int yhi = bc_host_ptr[BoundaryFieldIds::state_bc].hi(1);
    const int domain_lo_x = domain.smallEnd(0);
    const int domain_hi_face_x = domain.bigEnd(0) + 1;
    const int domain_lo_y = domain.smallEnd(1);
    const int domain_hi_face_y = domain.bigEnd(1) + 1;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(rho_denom,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);
        Box tbz = mfi.nodaltilebox(2);

        const Array4<const Real>& dd = rho_denom.const_array(mfi);
        const Array4<const Real>& dm = rho_numer.const_array(mfi);

        const Array4<const Real>& x_mom_view = xmom.const_array(mfi);
        const Array4<const Real>& y_mom_view = ymom.const_array(mfi);

        const Array4<Real>& bx = beta[0].array(mfi);
        const Array4<Real>& by = beta[1].array(mfi);
        const Array4<Real>& bz = beta[2].array(mfi);

        ParallelFor(tbx, tby, tbz,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            Real b = safe_ratio(dm(i,j,k,ConsDensity_comp) + dm(i-1,j,k,ConsDensity_comp),
                                 dd(i,j,k,ConsDensity_comp) + dd(i-1,j,k,ConsDensity_comp));
            if (i == domain_lo_x) {
                if (xlo == AtmSimBCType::ext_dir ||
                   (xlo == AtmSimBCType::ext_dir_flow_aware && x_mom_view(i,j,k) >= zero)) {
                    b = safe_ratio(dm(i-1,j,k,ConsDensity_comp), dd(i-1,j,k,ConsDensity_comp));
                }
            } else if (i == domain_hi_face_x) {
                if (xhi == AtmSimBCType::ext_dir ||
                   (xhi == AtmSimBCType::ext_dir_flow_aware && x_mom_view(i,j,k) <= zero)) {
                    b = safe_ratio(dm(i,j,k,ConsDensity_comp), dd(i,j,k,ConsDensity_comp));
                }
            }
            bx(i,j,k) = b;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            Real b = safe_ratio(dm(i,j,k,ConsDensity_comp) + dm(i,j-1,k,ConsDensity_comp),
                                 dd(i,j,k,ConsDensity_comp) + dd(i,j-1,k,ConsDensity_comp));
            if (j == domain_lo_y) {
                if (ylo == AtmSimBCType::ext_dir ||
                   (ylo == AtmSimBCType::ext_dir_flow_aware && y_mom_view(i,j,k) >= zero)) {
                    b = safe_ratio(dm(i,j-1,k,ConsDensity_comp), dd(i,j-1,k,ConsDensity_comp));
                }
            } else if (j == domain_hi_face_y) {
                if (yhi == AtmSimBCType::ext_dir ||
                   (yhi == AtmSimBCType::ext_dir_flow_aware && y_mom_view(i,j,k) <= zero)) {
                    b = safe_ratio(dm(i,j,k,ConsDensity_comp), dd(i,j,k,ConsDensity_comp));
                }
            }
            by(i,j,k) = b;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            bz(i,j,k) = safe_ratio(dm(i,j,k,ConsDensity_comp) + dm(i,j,k-1,ConsDensity_comp),
                                    dd(i,j,k,ConsDensity_comp) + dd(i,j,k-1,ConsDensity_comp));
        });
    }
}

void
ComputeAdvectiveFaceWeights (const MultiFab& rho_denom, const MultiFab& rho_numer,
                                const MultiFab& xmom, const MultiFab& ymom, const MultiFab& zmom,
                                Array<MultiFab,AMREX_SPACEDIM>& beta,
                                const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                                const Real horiz_upwind_frac, const Real vert_upwind_frac,
                                const Periodicity& period)
{
    BL_PROFILE("ComputeAdvectiveFaceWeights()");

    beta[0].define(xmom.boxArray(), xmom.DistributionMap(), 1, 0, MFInfo(), xmom.Factory());
    beta[1].define(ymom.boxArray(), ymom.DistributionMap(), 1, 0, MFInfo(), ymom.Factory());
    beta[2].define(zmom.boxArray(), zmom.DistributionMap(), 1, 0, MFInfo(), zmom.Factory());

    const IntVect ng = amrex::min(rho_denom.nGrowVect(), rho_numer.nGrowVect());
    MultiFab ratio(rho_denom.boxArray(), rho_denom.DistributionMap(), 1, ng);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(ratio,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& gbx = mfi.growntilebox(ng);
        const Array4<const Real>& dd = rho_denom.const_array(mfi);
        const Array4<const Real>& dm = rho_numer.const_array(mfi);
        const Array4<      Real>& q  = ratio.array(mfi);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            q(i,j,k) = safe_ratio(dm(i,j,k,ConsDensity_comp), dd(i,j,k,ConsDensity_comp));
        });
    }

    ratio.FillBoundary(period);

    for ( MFIter mfi(ratio); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();
        const GpuArray<const Array4<Real>, AMREX_SPACEDIM> base_view_arr{beta[0].array(mfi),
                                                                beta[1].array(mfi),
                                                                beta[2].array(mfi)};
        MakeScalarFaceFields(bx, ratio.const_array(mfi), 0, base_view_arr, 0,
                                       xmom.const_array(mfi), ymom.const_array(mfi), zmom.const_array(mfi),
                                       horiz_transport_kind, vert_transport_kind, horiz_upwind_frac, vert_upwind_frac);
    }
}
