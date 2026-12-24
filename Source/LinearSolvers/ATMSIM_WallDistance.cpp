#include "ATMSIM.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_Utils.H"
#include "ATMSIM_TerrainPoisson_3D_K.H"
#include "ATMSIM_TerrainGeometry.H"

#include "AMReX_MLMG.H"
#include "AMReX_MLABecLaplacian.H"

using namespace amrex;

static MultiFab
make_ground_slab (const MultiFab& z_node_heights, int klo)
{
    BoxList bl_ground = z_node_heights.boxArray().boxList();
    for (auto& b : bl_ground) { b.setRange(2,klo); }
    BoxArray ba_ground(std::move(bl_ground));
    IntVect ng_ground = z_node_heights.nGrowVect(); ng_ground[2] = 0;
    return MultiFab(ba_ground, z_node_heights.DistributionMap(), 1, ng_ground);
}

namespace atmsim_detail_PoissonWallDist {
void
verify_ground_gathered (const MultiFab& znd_surf_mf)
{
    Real ground_z_max = ReduceMax(znd_surf_mf, znd_surf_mf.nGrowVect(),
        [=] AMREX_GPU_HOST_DEVICE (Box const& bx, Array4<Real const> const& a) -> Real
        {
            Real m = std::numeric_limits<Real>::lowest();
            amrex::Loop(bx, [&] (int i, int j, int k) { m = amrex::max(m, a(i,j,k)); });
            return m;
        });
    ParallelAllReduce::Max(ground_z_max, ParallelContext::CommunicatorSub());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ground_z_max < Real(0.5) * sentinel_large_value,
        "solve_wall_dist: the surface nodes were not gathered onto every box");
}
}
using namespace atmsim_detail_PoissonWallDist;

void ATMSIM::compute_wall_dist (int lev)
{
    if (solveConfig.immersed_fraction_stress) { mark_ib_wall_faces_lev(lev); }

    if (solveConfig.turbSettings[lev].rans_model == ClosureType::None) { return; }

    solve_wall_dist(lev);

    if (solveConfig.advectionSettings.has_no_flux_faces) {
        thin_sheet_wall_dist(wall_dist_mf[lev],
                           solveConfig.advectionSettings.no_flux_x_faces,
                           solveConfig.advectionSettings.no_flux_y_faces,
                           solveConfig.advectionSettings.no_flux_z_faces,
                           geom[lev],
                           z_phys_center[lev]);

        fill_wall_dist_border(*wall_dist_mf[lev], geom[lev]);
    }
}

void ATMSIM::solve_wall_dist (int lev)
{
    BL_PROFILE("ATMSIM::solve_wall_dist()");

    bool has_wall{false};
    Orientation zlo(Direction::z, Orientation::low);
    if ( ( physical_bc_kind[zlo] == ATMSIM_BC::sfc_layer                      ) ||
         ( physical_bc_kind[zlo] == ATMSIM_BC::viscous_wall                       ) )
    {
        has_wall = true;
    }

    if (solveConfig.immersed_fraction_stress) {
        Print() << "Calculating wall distance from the immersed_somewhere surface (fraction-stress wall law)" << std::endl;
        AMREX_ALWAYS_ASSERT(blank_mf_list[lev]);
        const int klo = geom[lev].Domain().smallEnd(2);
        const DistributionMapping& dm = wall_dist_mf[lev]->DistributionMap();
        BoxList bl2d = wall_dist_mf[lev]->boxArray().boxList();
        for (Box& b : bl2d) { b.setRange(2, klo); }
        BoxArray ba_column(std::move(bl2d));
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ba_column.isDisjoint(),
            "solve_wall_dist: the immersed_somewhere wall distance needs one box per column at each level");
        immersed_wall_height[lev] = std::make_unique<MultiFab>(ba_column, dm, 1, 0);

        std::unique_ptr<MultiFab> height_coarse;
        if (lev > 0) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(immersed_wall_height[lev-1],
                "solve_wall_dist: the immersed_somewhere wall distance of a fine level needs the coarser level's");
            const IntVect rr = refRatio(lev-1);
            BoxArray coarse_column = ba_column; coarse_column.coarsen(rr);
            MultiFab tmp(coarse_column, dm, 1, 0);
            tmp.ParallelCopy(*immersed_wall_height[lev-1], 0, 0, 1, IntVect(0), IntVect(0), geom[lev-1].periodicity());
            height_coarse = std::make_unique<MultiFab>(ba_column, dm, 1, 0);
            for (MFIter mfi(*height_coarse); mfi.isValid(); ++mfi) {
                auto const hf = height_coarse->array(mfi);
                auto const hc = tmp.const_array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    hf(i,j,k) = hc(amrex::coarsen(i,rr[0]), amrex::coarsen(j,rr[1]), amrex::coarsen(k,rr[2]));
                });
            }
        }
        ib_wall_dist(*wall_dist_mf[lev], *blank_mf_list[lev], *z_phys_nd[lev], *z_phys_center[lev],
                           geom[lev].Domain(), solveConfig.immersed_small_volfrac,
                           immersed_wall_height[lev].get(), height_coarse.get());
        fill_wall_dist_border(*wall_dist_mf[lev], geom[lev]);
        return;
    }


    auto const& geomdata = geom[lev];
    auto const& dxinv    = geomdata.InvCellSizeArray();

    auto const& phys_height_arr = z_phys_nd[lev]->const_arrays();

    const int klo = geomdata.Domain().smallEnd(2);

    if (has_wall) {

        if (solveConfig.grid_kind == MeshType::UniformSpacing) {
            Print() << "Directly calculating direct wall distance for constant dz" << std::endl;
            const auto dx = geomdata.CellSizeArray();
            for (MFIter mfi(*wall_dist_mf[lev]); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.validbox();
                auto wall_dist_arr = wall_dist_mf[lev]->array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    wall_dist_arr(i, j, k) = (k - klo + half_value) * dx[2];
                });
            }
            fill_wall_dist_border(*wall_dist_mf[lev], geom[lev]);
            return;
        }

        if (solveConfig.grid_kind == MeshType::GradedSpacing) {
            Print() << "Directly calculating direct wall distance for stretched dz" << std::endl;
            MultiFab znd_surf_mf = make_ground_slab(*z_phys_nd[lev], klo);
            fill_ground_nodes(lev, znd_surf_mf);
            verify_ground_gathered(znd_surf_mf);
            for (MFIter mfi(*wall_dist_mf[lev]); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.validbox();
                auto wall_dist_arr = wall_dist_mf[lev]->array(mfi);
                const auto z_center_arr = z_phys_center[lev]->const_array(mfi);
                const auto znd_view = znd_surf_mf.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    wall_dist_arr(i, j, k) = z_center_arr(i, j, k) - znd_view(i, j, klo);
                });
            }
            fill_wall_dist_border(*wall_dist_mf[lev], geom[lev]);
            return;
        }
    }
    else
    {
        Error("No solid boundaries in the computational domain");
    }

    if (has_wall && solveConfig.wall_distance_method == "terrain_height") {
        Print() << "Calculating wall distance from the terrain height (normal-projected)" << std::endl;
        MultiFab znd_surf_mf = make_ground_slab(*z_phys_nd[lev], klo);
        fill_ground_nodes(lev, znd_surf_mf);
        verify_ground_gathered(znd_surf_mf);

        for (MFIter mfi(*wall_dist_mf[lev]); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            auto wall_dist_arr = wall_dist_mf[lev]->array(mfi);
            const auto z_center_arr = z_phys_center[lev]->const_array(mfi);
            const auto znd_view = znd_surf_mf.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                Real z_surf_val = fourth * ( znd_view(i,j,klo) + znd_view(i+1,j,klo)
                                       + znd_view(i,j+1,klo) + znd_view(i+1,j+1,klo) );
                Real h_xi  = Compute_scale_xi_AtKface (i, j, klo, dxinv, znd_view);
                Real h_eta = Compute_scale_eta_AtKface(i, j, klo, dxinv, znd_view);
                Real local_height_step = z_center_arr(i,j,k) - z_surf_val;
                wall_dist_arr(i, j, k) = amrex::max(local_height_step / std::sqrt(one + h_xi*h_xi + h_eta*h_eta),
                                               std::numeric_limits<Real>::epsilon());
            });
        }
        fill_wall_dist_border(*wall_dist_mf[lev], geom[lev]);
        return;
    }

    Print() << "Calculating Poisson wall distance for general terrain" << std::endl;

    Vector<Geometry>          scratch_geoms; scratch_geoms.push_back(geom[lev]);
    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(wall_dist_mf[lev]->boxArray());
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(wall_dist_mf[lev]->DistributionMap());

    Vector<MultiFab> rhs;
    Vector<MultiFab> phi;

    if (solveConfig.terrain_mode == TerrainKind::EB) {
        amrex::Error("Wall dist calc not implemented for EB");
    } else {
        rhs.resize(1);   rhs[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 0);
        phi.resize(1);   phi[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 1);
    }

    rhs[0].setVal(1.0);

    auto const dom_lo = lbound(geom[lev].Domain());
    auto const dom_hi = ubound(geom[lev].Domain());

    phi[0].setVal(0.0);


    amrex::Array<amrex::LinOpBCType,AMREX_SPACEDIM> linop_bc_lo, linop_bc_hi;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (geom[lev].isPeriodic(dir)) {
            linop_bc_lo[dir] = LinOpBCType::Periodic;
            linop_bc_hi[dir] = LinOpBCType::Periodic;
        } else {
            linop_bc_lo[dir] = LinOpBCType::Neumann;
            linop_bc_hi[dir] = LinOpBCType::Neumann;
        }
    }
    if (has_wall) {
        Print() << "  Poisson zlo BC is dirichlet" << std::endl;
        linop_bc_lo[2] = LinOpBCType::Dirichlet;
    }
    Print() << "  bc lo : " << linop_bc_lo << std::endl;
    Print() << "  bc hi : " << linop_bc_hi << std::endl;

    if (!solveConfig.advectionSettings.has_no_flux_faces && !has_wall) {
        Error("No solid boundaries in the computational domain");
    }

    LPInfo info;



    constexpr Real linop_alpha = zero;
    constexpr Real linop_beta = one;

    MLABecLaplacian mlabec(scratch_geoms, scratch_boxarrays, scratch_dmaps, info);

    mlabec.setScalars(linop_alpha, linop_beta);
    mlabec.setACoeffs(0, zero);
    Array<MultiFab, AMREX_SPACEDIM> beta;

    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        BoxArray ba_nodal_face = scratch_boxarrays[0];
        ba_nodal_face.surroundingNodes(idim);
        beta[idim].define(ba_nodal_face, scratch_dmaps[0], 1, 0);
    }

    auto face_coef0_arr = beta[0].arrays();
    auto face_coef1_arr = beta[1].arrays();
    auto face_coef2_arr = beta[2].arrays();


    ParallelFor(beta[0], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
        face_coef0_arr[b](i, j, k) = Evaluate_Metric_zeta_AtIface(i, j, k, dxinv, phys_height_arr[b]);;
    });
    ParallelFor(beta[1], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
        face_coef1_arr[b](i, j, k) = Evaluate_Metric_zeta_AtJface(i, j, k, dxinv, phys_height_arr[b]);;
    });
    ParallelFor(beta[2], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
        Real inv_metric_zeta = one / Compute_scale_zeta_AtKface(i, j, k, dxinv, phys_height_arr[b]);
        Real h_xi = Compute_scale_xi_AtKface(i, j, k, dxinv, phys_height_arr[b]);
        Real h_eta = Compute_scale_eta_AtKface(i, j, k, dxinv, phys_height_arr[b]);
        face_coef2_arr[b](i, j, k) = inv_metric_zeta * (1 + h_xi*h_xi + h_eta*h_eta);
    });

    mlabec.setBCoeffs(0, GetArrOfConstPtrs(beta));

    auto rhs_arr = rhs[0].arrays();
    ParallelFor(rhs[0], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
        rhs_arr[b](i, j, k) = Evaluate_Metric_zeta_AtCellCenter(i, j, k, dxinv, phys_height_arr[b]);
    });

    mlabec.setDomainBC(linop_bc_lo, linop_bc_hi);

    if (lev > 0) {
        mlabec.setCoarseFineBC(nullptr, ref_ratio[lev-1], LinOpBCType::Neumann);
    }

    mlabec.setLevelBC(0, nullptr);

    const Real reltol = solveConfig.elliptic_rel_tol;
    const Real abstol = solveConfig.elliptic_abs_tol;
    const int num_corr = solveConfig.corr_passes;
    constexpr int max_iter = 100;

    MLMG mlmg(mlabec);
    mlmg.setMaxIter(max_iter);
    mlmg.setVerbose(mg_verbose);
    mlmg.setBottomVerbose(0);

    for (int corr_iter=0; corr_iter <= num_corr; ++corr_iter) {
        Print()<< "Solving wall distance poisson, corr_iter=" << corr_iter << std::endl;

        mlmg.solve(GetVecOfPtrs(phi),
                   GetVecOfConstPtrs(rhs),
                   reltol, abstol);


        phi[0].FillBoundary(geom[lev].periodicity());

        if (!geom[lev].isPeriodic(0)) {
            for (MFIter mfi(phi[0],true); mfi.isValid(); ++mfi)
            {
                Box bx = mfi.tilebox();
                const Array4<Real>& phi_arr = phi[0].array(mfi);
                if (bx.smallEnd(0) <= dom_lo.x) {
                    ParallelFor(makeSlab(bx,0,dom_lo.x),
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        phi_arr(i-1,j,k) =  phi_arr(i,j,k);
                    });
                }
                if (bx.bigEnd(0) >= dom_hi.x) {
                    ParallelFor(makeSlab(bx,0,dom_hi.x),
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        phi_arr(i+1,j,k) =  phi_arr(i,j,k);
                    });
                }
            }
        }

        if (!geom[lev].isPeriodic(1)) {
            for (MFIter mfi(phi[0],true); mfi.isValid(); ++mfi)
            {
                Box bx = mfi.tilebox();
                Box bx2(bx); bx2.grow(0,1);
                const Array4<Real>& phi_arr = phi[0].array(mfi);
                if (bx.smallEnd(1) <= dom_lo.y) {
                    ParallelFor(makeSlab(bx2,1,dom_lo.y),
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        phi_arr(i,j-1,k) =  phi_arr(i,j,k);
                    });
                }
                if (bx.bigEnd(1) >= dom_hi.y) {
                    ParallelFor(makeSlab(bx2,1,dom_hi.y),
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        phi_arr(i,j+1,k) =  phi_arr(i,j,k);
                    });
                }

            }
        }

        for (MFIter mfi(phi[0],true); mfi.isValid(); ++mfi)
        {
            Box bx = mfi.tilebox();
            Box bx3(bx); bx3.grow(0,1); bx3.grow(1,1);
            const Array4<Real>& phi_arr = phi[0].array(mfi);
            if (bx.smallEnd(2) <= dom_lo.z) {
                ParallelFor(makeSlab(bx3,2,dom_lo.z),
                [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    phi_arr(i,j,k-1) = -phi_arr(i,j,k);
                });
            }
            if (bx.bigEnd(2) >= dom_hi.z) {
                ParallelFor(makeSlab(bx3,2,dom_hi.z),
                [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    phi_arr(i,j,k+1) =  phi_arr(i,j,k);
                });
            }
        }

        auto const& phi_arr = phi[0].const_arrays();
        auto wall_dist_arr = wall_dist_mf[lev]->arrays();

        ParallelFor(*wall_dist_mf[lev], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
            const auto& p  = phi_arr[b];
            const auto& zp = phys_height_arr[b];
            Real phi_grad_xi   = half_value * (p(i+1,j,k) - p(i-1,j,k)) * dxinv[0];
            Real phi_grad_eta  = half_value * (p(i,j+1,k) - p(i,j-1,k)) * dxinv[1];
            Real phi_grad_zeta = half_value * (p(i,j,k+1) - p(i,j,k-1)) * dxinv[2];
            Real h_zeta  = Evaluate_Metric_zeta_AtCellCenter(i, j, k, dxinv, zp);
            Real h_xi    = Evaluate_Metric_xi_AtCellCenter  (i, j, k, dxinv, zp);
            Real h_eta   = Evaluate_Metric_eta_AtCellCenter (i, j, k, dxinv, zp);
            Real dpdz = phi_grad_zeta / h_zeta;
            Real dpdx = phi_grad_xi  - h_xi  * dpdz;
            Real dpdy = phi_grad_eta - h_eta * dpdz;

            Real phi_grad_normsq = dpdx*dpdx + dpdy*dpdy + dpdz*dpdz;
            Real phi_grad_norm = std::sqrt(phi_grad_normsq);
            wall_dist_arr[b](i, j, k) = -phi_grad_norm + std::sqrt(phi_grad_normsq + 2*phi_arr[b](i, j, k));
            if (num_corr > 0) {
                Real phi_grad_zeta_xlo = fourth * dxinv[2] * ( phi_arr[b](i  , j, k+1) - phi_arr[b](i  , j, k-1)
                                                      + phi_arr[b](i-1, j, k+1) - phi_arr[b](i-1, j, k-1) );
                Real phi_grad_zeta_xhi = fourth * dxinv[2] * ( phi_arr[b](i  , j, k+1) - phi_arr[b](i  , j, k-1)
                                                      + phi_arr[b](i+1, j, k+1) - phi_arr[b](i+1, j, k-1) );
                Real metric_xi_xlo = Evaluate_Metric_xi_AtIface(i  , j, k, dxinv, phys_height_arr[b]);
                Real metric_xi_xhi = Evaluate_Metric_xi_AtIface(i+1, j, k, dxinv, phys_height_arr[b]);

                Real phi_grad_zeta_ylo = fourth * dxinv[2] * ( phi_arr[b](i, j  , k+1) - phi_arr[b](i, j  , k-1)
                                                      + phi_arr[b](i, j-1, k+1) - phi_arr[b](i, j-1, k-1) );
                Real phi_grad_zeta_yhi = fourth * dxinv[2] * ( phi_arr[b](i, j  , k+1) - phi_arr[b](i, j  , k-1)
                                                      + phi_arr[b](i, j+1, k+1) - phi_arr[b](i, j+1, k-1) );
                Real metric_eta_ylo = Evaluate_Metric_eta_AtJface(i, j  , k, dxinv, phys_height_arr[b]);
                Real metric_eta_yhi = Evaluate_Metric_eta_AtJface(i, j+1, k, dxinv, phys_height_arr[b]);

                Real phi_grad_xi_zlo = fourth * dxinv[0] * ( phi_arr[b](i+1, j, k  ) - phi_arr[b](i-1, j, k  )
                                                    + phi_arr[b](i+1, j, k-1) - phi_arr[b](i-1, j, k-1) );
                Real phi_grad_xi_zhi = fourth * dxinv[0] * ( phi_arr[b](i+1, j, k  ) - phi_arr[b](i-1, j, k  )
                                                    + phi_arr[b](i+1, j, k+1) - phi_arr[b](i-1, j, k+1) );
                Real metric_xi_zlo = Compute_scale_xi_AtKface(i, j, k  , dxinv, phys_height_arr[b]);
                Real metric_xi_zhi = Compute_scale_xi_AtKface(i, j, k+1, dxinv, phys_height_arr[b]);

                Real phi_grad_eta_zlo = fourth * dxinv[1] * ( phi_arr[b](i, j+1, k  ) - phi_arr[b](i, j-1, k  )
                                                     + phi_arr[b](i, j+1, k-1) - phi_arr[b](i, j-1, k-1) );
                Real phi_grad_eta_zhi = fourth * dxinv[1] * ( phi_arr[b](i, j+1, k  ) - phi_arr[b](i, j-1, k  )
                                                     + phi_arr[b](i, j+1, k+1) - phi_arr[b](i, j-1, k+1) );
                Real metric_eta_zlo = Compute_scale_eta_AtKface(i, j, k  , dxinv, phys_height_arr[b]);
                Real metric_eta_zhi = Compute_scale_eta_AtKface(i, j, k+1, dxinv, phys_height_arr[b]);

                Real detJ = Evaluate_Metric_zeta_AtCellCenter(i, j, k, dxinv, phys_height_arr[b]);

                rhs_arr[b](i, j, k) = detJ
                                    - dxinv[0] * ( metric_xi_xhi * phi_grad_zeta_xhi - metric_xi_xlo * phi_grad_zeta_xlo)
                                    - dxinv[1] * ( metric_eta_yhi * phi_grad_zeta_yhi - metric_eta_ylo * phi_grad_zeta_ylo)
                                    - dxinv[2] * ( metric_xi_zhi * phi_grad_xi_zhi - metric_xi_zlo * phi_grad_xi_zlo
                                                 + metric_eta_zhi * phi_grad_eta_zhi - metric_eta_zlo * phi_grad_eta_zlo);
            }
        });
    }

    fill_wall_dist_border(*wall_dist_mf[lev], geom[lev]);
}

void ATMSIM::fill_ground_nodes (int lev, MultiFab& znd_surf_mf)
{
    const IntVect ng = znd_surf_mf.nGrowVect();
    znd_surf_mf.setVal(sentinel_large_value);
    znd_surf_mf.ParallelCopy(*z_phys_nd[lev], 0, 0, 1, ng, ng, geom[lev].periodicity());
    if (lev == 0) { return; }

    Real zmax = ReduceMax(znd_surf_mf, ng,
        [=] AMREX_GPU_HOST_DEVICE (Box const& bx, Array4<Real const> const& a) -> Real
        {
            Real m = std::numeric_limits<Real>::lowest();
            amrex::Loop(bx, [&] (int i, int j, int k) { m = amrex::max(m, a(i,j,k)); });
            return m;
        });
    ParallelAllReduce::Max(zmax, ParallelContext::CommunicatorSub());
    if (zmax < Real(0.5) * sentinel_large_value) { return; }

    const int klo = geom[lev].Domain().smallEnd(2);
    BoxList bl_coarse = z_phys_nd[lev-1]->boxArray().boxList();
    for (auto& b : bl_coarse) { b.setRange(2,klo); }
    BoxArray ba_c(std::move(bl_coarse));
    IntVect ng_c = z_phys_nd[lev-1]->nGrowVect(); ng_c[2] = 0;
    MultiFab ground_c(ba_c, z_phys_nd[lev-1]->DistributionMap(), 1, ng_c);
    fill_ground_nodes(lev-1, ground_c);

    MultiFab ground_f(znd_surf_mf.boxArray(), znd_surf_mf.DistributionMap(), 1, ng);
    InterpFromCoarseLevel(ground_f, ng, ng, ground_c, 0, 0, 1, geom[lev-1], geom[lev],
                          refRatio(lev-1), &node_bilinear_interp, domain_bc_records, BoundaryFieldIds::state_bc);

    for (MFIter mfi(znd_surf_mf); mfi.isValid(); ++mfi) {
        const Array4<Real      > s_a = znd_surf_mf.array(mfi);
        const Array4<Real const> f_a = ground_f.const_array(mfi);
        const Real big = Real(0.5) * sentinel_large_value;
        ParallelFor(mfi.growntilebox(ng), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (s_a(i,j,k) >= big) { s_a(i,j,k) = f_a(i,j,k); }
        });
    }
}

void ATMSIM::mark_ib_wall_faces_lev (int lev)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(solveConfig.grid_kind == MeshType::UniformSpacing,
        "sim.if_wall_form = fractional_wall_stress needs a constant-dz mesh");
    AMREX_ALWAYS_ASSERT(blank_mf_list[lev]);
    const BoxArray& ba = grids[lev];
    const DistributionMapping& dm = dmap[lev];
    immersed_wall_xzface[lev] = std::make_unique<MultiFab>(convert(ba, IntVect(1,0,1)), dm, 1, 1);
    immersed_wall_yzface[lev] = std::make_unique<MultiFab>(convert(ba, IntVect(0,1,1)), dm, 1, 1);
    immersed_wall_zface[lev] = std::make_unique<MultiFab>(convert(ba, IntVect(0,0,1)), dm, 1, 1);
    immersed_wall_heat_flux[lev]    = std::make_unique<MultiFab>(ba, dm, 1, 0);
    immersed_wall_heat_flux[lev]->setVal(zero);
    if (solveConfig.humid_indices.qv != MoistureSlots::absent) {
        immersed_wall_moisture_flux[lev] = std::make_unique<MultiFab>(ba, dm, 1, 0);
        immersed_wall_moisture_flux[lev]->setVal(zero);
    }
    if (solveConfig.immersed_wall_tke) {
        immersed_wall_tke_target[lev] = std::make_unique<MultiFab>(ba, dm, 1, 0);
        immersed_wall_tke_target[lev]->setVal(-one);
    }
    mark_ib_wall_faces(*blank_mf_list[lev], *immersed_wall_xzface[lev], *immersed_wall_yzface[lev],
                            *immersed_wall_zface[lev],
                            geom[lev].Domain(), solveConfig.immersed_small_volfrac,
                            solveConfig.immersed_wall_face_spacing, geom[lev].CellSize(2), solveConfig.immersed_z0);
}
