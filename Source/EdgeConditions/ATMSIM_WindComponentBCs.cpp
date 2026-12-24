#include "AMReX_PhysBCFunct.H"
#include <AtmSim_PhysBCFunctor.H>
#include "AtmSim_ProbCommon.H"

using namespace amrex;

void AtmSimBoundaryFiller_u::fill_lateral_wind_u (const Array4<Real>& dest_arr,
                                                const Array4<Real const>& wind_u_arr,
                                                const Array4<Real const>& wind_v_arr,
                                                const Box& bx, const Box& domain, int bccomp,
                                                const double  )
{
    BL_PROFILE_VAR("fill_lateral_wind_u()",fill_lateral_wind_u);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    const auto& wind_u_lo = lbound(wind_u_arr);
    const auto& wind_u_hi = ubound(wind_u_arr);
    const auto& wind_v_lo = lbound(wind_v_arr);
    const auto& wind_v_hi = ubound(wind_v_arr);


    Vector<BCRec> bcrs(1);
    setBC(enclosedCells(bx), domain, bccomp, 0, 1, m_domain_bc_records, bcrs);

    Gpu::DeviceVector<BCRec> edge_recs_dev(1);
    Gpu::copyAsync(Gpu::hostToDevice, bcrs.begin(), bcrs.end(), edge_recs_dev.begin());
    const BCRec* edge_rec_ptr = edge_recs_dev.data();

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>,1> dirichlet_vals_d;

    for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
        dirichlet_vals_d[0][ori] = m_bc_fixed_vals[bccomp][ori];
    }

    GeometryData const& geomdata = m_geom.data();
    bool wraps_x = geomdata.isPeriodic(0);
    bool cyclic_in_y = geomdata.isPeriodic(1);

    if (!wraps_x)
    {
        Real* wind_u_bc_ptr = m_xvel_bc_data;
        Box box_xlo(bx);  box_xlo.setBig  (0,dom_lo.x-1);
        Box box_xhi(bx);  box_xhi.setSmall(0,dom_hi.x+2);
        Box region_xlo_face(bx); region_xlo_face.setSmall(0,dom_lo.x  ); region_xlo_face.setBig(0,dom_lo.x  );
        Box region_xhi_face(bx); region_xhi_face.setSmall(0,dom_hi.x+1); region_xhi_face.setBig(0,dom_hi.x+1);
        ParallelFor(box_xlo, region_xlo_face,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int mirror_i = 2*dom_lo.x - i;
                if (edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][0];
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_lo.x,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) >= zero) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][0];
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(dom_lo.x,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(dom_lo.x,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::neumann_int) {
                    dest_arr(i,j,k) = (Real(4.0)*dest_arr(dom_lo.x+1,j,k) - dest_arr(dom_lo.x+2,j,k))/three;
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_i = (dom_lo.x - i);
                    dest_arr(i,j,k) = (one + ghost_dist_i)*dest_arr(dom_lo.x,j,k) - ghost_dist_i*dest_arr(dom_lo.x+1,j,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir) {
                      dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][0];
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_lo.x,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) >= zero) {
                      dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][0];
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::neumann_int) {
                      dest_arr(i,j,k) = (Real(4.0)*dest_arr(dom_lo.x+1,j,k) - dest_arr(dom_lo.x+2,j,k))/three;
                }
            }
        );
        ParallelFor(box_xhi, region_xhi_face,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int mirror_i =  2*(dom_hi.x + 1) - i;
                if (edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][3];
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_hi.x+1,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) <= zero) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][3];
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(dom_hi.x+1,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(dom_hi.x+1,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::neumann_int) {
                    dest_arr(i,j,k) = (Real(4.0)*dest_arr(dom_hi.x,j,k) - dest_arr(dom_hi.x-1,j,k))/three;
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_i = (i - dom_hi.x - 1);
                    dest_arr(i,j,k) = (one + ghost_dist_i)*dest_arr(dom_hi.x+1,j,k) - ghost_dist_i*dest_arr(dom_hi.x,j,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][3];
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_hi.x+1,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) <= zero) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][3];
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::neumann_int) {
                    dest_arr(i,j,k) = (Real(4.0)*dest_arr(dom_hi.x,j,k) - dest_arr(dom_hi.x-1,j,k))/three;
                }
            }
        );
    }

    if (!cyclic_in_y)
    {
        Real* wind_u_bc_ptr = m_xvel_bc_data;
        Box box_ylo(bx);  box_ylo.setBig  (1,dom_lo.y-1);
        Box box_yhi(bx);  box_yhi.setSmall(1,dom_hi.y+1);
        ParallelFor(box_ylo, box_yhi,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_j = 2*dom_lo.y - 1 - j;
                if (edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][1];
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_lo.y,Clamp(k,wind_v_lo.z,wind_v_hi.z)) >= zero) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][1];
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_lo.y,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_lo.y,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_j = (dom_lo.y - j);
                    dest_arr(i,j,k) = (one + ghost_dist_j)*dest_arr(i,dom_lo.y,k) - ghost_dist_j*dest_arr(i,dom_lo.y+1,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_j =  2*dom_hi.y + 1 - j;
                if (edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][4];
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_hi.y+1,Clamp(k,wind_v_lo.z,wind_v_hi.z)) <= zero) {
                    dest_arr(i,j,k) = (wind_u_bc_ptr) ? wind_u_bc_ptr[k] : dirichlet_vals_d[0][4];
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_hi.y,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_hi.y,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_j = (j - dom_hi.y);
                    dest_arr(i,j,k) = (one + ghost_dist_j)*dest_arr(i,dom_hi.y,k) - ghost_dist_j*dest_arr(i,dom_hi.y-1,k);
                }
            }
        );
    }

    Gpu::streamSynchronize();
}

void AtmSimBoundaryFiller_u::fill_vertical_wind_u (const Array4<Real>& dest_arr,
                                                 const Box& bx, const Box& domain,
                                                 const Array4<Real const>& z_phys_nd,
                                                 const Array4<Real const>& mf_x,
                                                 const Array4<Real const>& mf_y,
                                                 const GpuArray<Real,AMREX_SPACEDIM> dxInv,
                                                 int bccomp,
                                                 const double  )
{
    BL_PROFILE_VAR("fill_vertical_wind_u()",fill_vertical_wind_u);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    Box per_grown_domain(domain);
    int periodic_pad_x = (m_geom.isPeriodic(0)) ? 1 : 0;
    int periodic_pad_y = (m_geom.isPeriodic(1)) ? 1 : 0;
    per_grown_domain.grow(IntVect(periodic_pad_x,periodic_pad_y,0));
    const auto& periodic_domain_lo = lbound(per_grown_domain);
    const auto& periodic_domain_hi = ubound(per_grown_domain);

    GeometryData const& geomdata = m_geom.data();

    Vector<BCRec> bcrs(1);
    setBC(enclosedCells(bx), domain, bccomp, 0, 1, m_domain_bc_records, bcrs);

    Gpu::DeviceVector<BCRec> edge_recs_dev(1);
    Gpu::copyAsync(Gpu::hostToDevice, bcrs.begin(), bcrs.end(), edge_recs_dev.begin());
    const BCRec* edge_rec_ptr = edge_recs_dev.data();

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>,1> dirichlet_vals_d;

    for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
        dirichlet_vals_d[0][ori] = m_bc_fixed_vals[bccomp][ori];
    }

    {
        Box z_lo_ghost_box(bx);  z_lo_ghost_box.setBig  (2,dom_lo.z-1);
        Box z_hi_ghost_box(bx);  z_hi_ghost_box.setSmall(2,dom_hi.z+1);
        ParallelFor(z_lo_ghost_box, z_hi_ghost_box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int k_mirror = 2*dom_lo.z - 1 - k;
                if (edge_rec_ptr[0].lo(2) == AtmSimBCType::ext_dir) {
                        dest_arr(i,j,k) = dirichlet_vals_d[0][2];
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_lo.z);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_lo.z);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::hoextrap) {
                    Real ghost_depth = (dom_lo.z - k);
                    dest_arr(i,j,k) = (one + ghost_depth)*dest_arr(i,j,dom_lo.z) - ghost_depth*dest_arr(i,j,dom_lo.z+1);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int k_mirror =  2*dom_hi.z + 1 - k;
                if (edge_rec_ptr[0].hi(2) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = dirichlet_vals_d[0][5];
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_hi.z);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_hi.z);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::hoextrap){
                    Real ghost_depth = (k - dom_hi.z);
                    dest_arr(i,j,k) = (one + ghost_depth)*dest_arr(i,j,dom_hi.z) - ghost_depth*dest_arr(i,j,dom_hi.z-1);
                }
            }
        );
    }

    if (m_height_nodes) {
        const auto&  region_lo = lbound(bx);
        const auto&  region_hi = ubound(bx);

        const auto& height_lo = lbound(Box(z_phys_nd));
        const auto& height_hi = ubound(Box(z_phys_nd));

        const auto& map_factor_lo = lbound(Box(mf_x));
        const auto& map_factor_hi = ubound(Box(mf_x));

        if (bcrs[0].lo(2) == AtmSimBCType::foextrap) {
            Box column_region = bx;
            column_region.setBig(2,-1);
            column_region.setSmall(2,bx.smallEnd()[2]);
            int k0 = 0;

            Real dz = geomdata.CellSize(2);

            ParallelFor(column_region, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int ii = amrex::min(amrex::max(i,periodic_domain_lo.x),periodic_domain_hi.x);
                    ii = amrex::min(amrex::max(ii,height_lo.x),height_hi.x);
                int jj = amrex::min(amrex::max(j,periodic_domain_lo.y),periodic_domain_hi.y);
                    jj = amrex::min(amrex::max(jj,height_lo.y),height_hi.y);

                Real metric_xi   = Evaluate_Metric_xi_AtIface  (ii, jj, k0, dxInv, z_phys_nd);
                Real metric_eta  = Evaluate_Metric_eta_AtIface (ii, jj, k0, dxInv, z_phys_nd);
                Real metric_zeta = Evaluate_Metric_zeta_AtIface(ii, jj, k0, dxInv, z_phys_nd);

                int im = amrex::min(amrex::max(ii,map_factor_lo.x),map_factor_hi.x);
                int jm = amrex::min(amrex::max(jj,map_factor_lo.y),map_factor_hi.y);
                Real mfx = (mf_x) ? mf_x(im,jm,0) : one;
                Real mfy = (mf_y) ? mf_y(im,jm,0) : one;
                Real slope_x = mfx * metric_xi;
                Real slope_y = mfy * metric_eta;

                Real CellDiffX, CellDiffY;
                if ( i < dom_lo.x-1 || i > dom_hi.x+1 || (i+1 > region_hi.x && i-1 < region_lo.x) ) {
                    CellDiffX = zero;
                } else if (i+1 > region_hi.x) {
                    CellDiffX =       dxInv[0] * (dest_arr(i  ,j,k0) - dest_arr(i-1,j,k0));
                } else if (i-1 < region_lo.x) {
                    CellDiffX =       dxInv[0] * (dest_arr(i+1,j,k0) - dest_arr(i  ,j,k0));
                } else {
                    CellDiffX = half_value * dxInv[0] * (dest_arr(i+1,j,k0) - dest_arr(i-1,j,k0));
                }

                if ( j < dom_lo.y-1 || j > dom_hi.y+1 || (j+1 > region_hi.y && j-1 < region_lo.y) ) {
                    CellDiffY = zero;
                } else if (j+1 > region_hi.y) {
                    CellDiffY =       dxInv[1] * (dest_arr(i,j  ,k0) - dest_arr(i,j-1,k0));
                } else if (j-1 < region_lo.y) {
                    CellDiffY =       dxInv[1] * (dest_arr(i,j+1,k0) - dest_arr(i,j  ,k0));
                } else {
                    CellDiffY = half_value * dxInv[1] * (dest_arr(i,j+1,k0) - dest_arr(i,j-1,k0));
                }

                Real terrain_weight =  metric_zeta / ( slope_x*slope_x + slope_y*slope_y + one );

                dest_arr(i,j,k) -= dz * terrain_weight * ( mfx * slope_x * CellDiffX + mfy * slope_y * CellDiffY );
            });
        }
    }
    Gpu::streamSynchronize();
}

void AtmSimBoundaryFiller_v::fill_lateral_wind_v (const Array4<Real>& dest_arr,
                                                const Array4<Real const>& wind_u_arr,
                                                const Array4<Real const>& wind_v_arr,
                                                const Box& bx, const Box& domain,
                                                int bccomp, const double  )
{
    BL_PROFILE_VAR("fill_lateral_wind_v()",fill_lateral_wind_v);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    const auto& wind_u_lo = lbound(wind_u_arr);
    const auto& wind_u_hi = ubound(wind_u_arr);
    const auto& wind_v_lo = lbound(wind_v_arr);
    const auto& wind_v_hi = ubound(wind_v_arr);

    Vector<BCRec> bcrs(1);
    setBC(enclosedCells(bx), domain, bccomp, 0, 1, m_domain_bc_records, bcrs);


    Gpu::DeviceVector<BCRec> edge_recs_dev(1);
    Gpu::copyAsync(Gpu::hostToDevice, bcrs.begin(), bcrs.end(), edge_recs_dev.begin());
    const BCRec* edge_rec_ptr = edge_recs_dev.data();

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>, 1> dirichlet_vals_d;

    for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
        dirichlet_vals_d[0][ori] = m_bc_fixed_vals[bccomp][ori];
    }

    GeometryData const& geomdata = m_geom.data();
    bool wraps_x = geomdata.isPeriodic(0);
    bool cyclic_in_y = geomdata.isPeriodic(1);

    if (!wraps_x)
    {
        Real* wind_v_bc_ptr = m_yvel_bc_data;
        Box box_xlo(bx);  box_xlo.setBig  (0,dom_lo.x-1);
        Box box_xhi(bx);  box_xhi.setSmall(0,dom_hi.x+1);
        ParallelFor(box_xlo, box_xhi,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_i = 2*dom_lo.x - 1 - i;
                if (edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][0];
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_lo.x,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) >= zero) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][0];
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].lo(0) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(dom_lo.x,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(dom_lo.x,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].lo(0) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_i = (dom_lo.x - i);
                    dest_arr(i,j,k) = (one + ghost_dist_i)*dest_arr(dom_lo.x,j,k) - ghost_dist_i*dest_arr(dom_lo.x+1,j,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_i =  2*dom_hi.x + 1 - i;
                if (edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][3];
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_hi.x+1,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) <= zero) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][3];
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].hi(0) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(dom_hi.x,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(dom_hi.x,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(mirror_i,j,k);
                } else if (edge_rec_ptr[0].hi(0) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_i = (i - dom_hi.x);
                    dest_arr(i,j,k) = (one + ghost_dist_i)*dest_arr(dom_hi.x,j,k) - ghost_dist_i*dest_arr(dom_hi.x-1,j,k);
                }
            }
        );
    }

    if (!cyclic_in_y)
    {
        Real* wind_v_bc_ptr = m_yvel_bc_data;
        Box box_ylo(bx);  box_ylo.setBig  (1,dom_lo.y-1);
        Box box_yhi(bx);  box_yhi.setSmall(1,dom_hi.y+2);
        Box region_ylo_face(bx); region_ylo_face.setSmall(1,dom_lo.y  ); region_ylo_face.setBig(1,dom_lo.y  );
        Box region_yhi_face(bx); region_yhi_face.setSmall(1,dom_hi.y+1); region_yhi_face.setBig(1,dom_hi.y+1);
        ParallelFor(box_ylo, region_ylo_face,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int mirror_j = 2*dom_lo.y - j;
                if (edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][1];
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_lo.y,Clamp(k,wind_v_lo.z,wind_v_hi.z)) >= zero) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][1];
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_lo.y,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_lo.y,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::neumann_int) {
                    dest_arr(i,j,k) = (Real(4.0)*dest_arr(i,dom_lo.y+1,k) - dest_arr(i,dom_lo.y+2,k))/three;
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_j = (dom_lo.y - j);
                    dest_arr(i,j,k) = (one + ghost_dist_j)*dest_arr(i,dom_lo.y,k) - ghost_dist_j*dest_arr(i,dom_lo.y+1,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][1];
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_lo.y,Clamp(k,wind_v_lo.z,wind_v_hi.z)) >= zero) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][1];
                } else if (edge_rec_ptr[0].lo(1) == AtmSimBCType::neumann_int) {
                    dest_arr(i,j,k) = (Real(4.0)*dest_arr(i,dom_lo.y+1,k) - dest_arr(i,dom_lo.y+2,k))/three;
                }
            }
        );
        ParallelFor(box_yhi, region_yhi_face,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int mirror_j =  2*(dom_hi.y + 1) - j;
                if (edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][4];
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_hi.y+1,Clamp(k,wind_v_lo.z,wind_v_hi.z)) <= zero) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][4];
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::foextrap ||
                           edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_hi.y+1,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_hi.y+1,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,mirror_j,k);
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::neumann_int) {
                   dest_arr(i,j,k) = (Real(4.0)*dest_arr(i,dom_hi.y,k) - dest_arr(i,dom_hi.y-1,k))/three;
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::hoextrap) {
                    Real ghost_dist_j = (j - dom_hi.y - 1);
                    dest_arr(i,j,k) = (one + ghost_dist_j)*dest_arr(i,dom_hi.y+1,k) - ghost_dist_j*dest_arr(i,dom_hi.y,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][4];
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_hi.y+1,Clamp(k,wind_v_lo.z,wind_v_hi.z)) <= zero) {
                    dest_arr(i,j,k) = (wind_v_bc_ptr) ? wind_v_bc_ptr[k] : dirichlet_vals_d[0][4];
                } else if (edge_rec_ptr[0].hi(1) == AtmSimBCType::neumann_int) {
                    dest_arr(i,j,k) = (Real(4.0)*dest_arr(i,dom_hi.y,k) - dest_arr(i,dom_hi.y-1,k))/three;
                }
            }
        );
    }
    Gpu::streamSynchronize();
}


void AtmSimBoundaryFiller_v::fill_vertical_wind_v (const Array4<Real>& dest_arr,
                                                 const Box& bx, const Box& domain,
                                                 const Array4<Real const>& z_phys_nd,
                                                 const Array4<Real const>& mf_x,
                                                 const Array4<Real const>& mf_y,
                                                 const GpuArray<Real,AMREX_SPACEDIM> dxInv,
                                                 int bccomp, const double  )
{
    BL_PROFILE_VAR("fill_vertical_wind_v()",fill_vertical_wind_v);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    Box per_grown_domain(domain);
    int periodic_pad_x = (m_geom.isPeriodic(0)) ? 1 : 0;
    int periodic_pad_y = (m_geom.isPeriodic(1)) ? 1 : 0;
    per_grown_domain.grow(IntVect(periodic_pad_x,periodic_pad_y,0));
    const auto& periodic_domain_lo = lbound(per_grown_domain);
    const auto& periodic_domain_hi = ubound(per_grown_domain);

    Vector<BCRec> bcrs(1);
    setBC(enclosedCells(bx), domain, bccomp, 0, 1, m_domain_bc_records, bcrs);


    Gpu::DeviceVector<BCRec> edge_recs_dev(1);
    Gpu::copyAsync(Gpu::hostToDevice, bcrs.begin(), bcrs.end(), edge_recs_dev.begin());
    const BCRec* edge_rec_ptr = edge_recs_dev.data();

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>, 1> dirichlet_vals_d;

    for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
        dirichlet_vals_d[0][ori] = m_bc_fixed_vals[bccomp][ori];
    }

    GeometryData const& geomdata = m_geom.data();

    {
        Box z_lo_ghost_box(bx);  z_lo_ghost_box.setBig  (2,dom_lo.z-1);
        Box z_hi_ghost_box(bx);  z_hi_ghost_box.setSmall(2,dom_hi.z+1);
        ParallelFor(z_lo_ghost_box, z_hi_ghost_box,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int k_mirror = 2*dom_lo.z - 1 - k;
                if (edge_rec_ptr[0].lo(2) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = dirichlet_vals_d[0][2];
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_lo.z);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_lo.z);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].lo(2) == AtmSimBCType::hoextrap) {
                    Real ghost_depth = (dom_lo.z - k);
                    dest_arr(i,j,k) = (one + ghost_depth)*dest_arr(i,j,dom_lo.z) - ghost_depth*dest_arr(i,j,dom_lo.z+1);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int k_mirror =  2*dom_hi.z + 1 - k;
                if (edge_rec_ptr[0].hi(2) == AtmSimBCType::ext_dir) {
                    dest_arr(i,j,k) = dirichlet_vals_d[0][5];
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::foextrap) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_hi.z);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,j,dom_hi.z);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,j,k_mirror);
                } else if (edge_rec_ptr[0].hi(2) == AtmSimBCType::hoextrap){
                    Real ghost_depth = (k - dom_hi.z);
                    dest_arr(i,j,k) = (one + ghost_depth)*dest_arr(i,j,dom_hi.z) - ghost_depth*dest_arr(i,j,dom_hi.z-1);
                }
            }
        );
    }

    if (m_height_nodes) {

        const auto&  region_lo = lbound(bx);
        const auto&  region_hi = ubound(bx);

        const auto&  height_lo = lbound(Box(z_phys_nd));
        const auto&  height_hi = ubound(Box(z_phys_nd));

        const auto& map_factor_lo = lbound(Box(mf_x));
        const auto& map_factor_hi = ubound(Box(mf_x));

        if(bcrs[0].lo(2) == AtmSimBCType::foextrap) {
            Box column_region = bx;
            column_region.setBig(2,-1);
            column_region.setSmall(2,bx.smallEnd()[2]);
            int k0 = 0;

            Real dz = geomdata.CellSize(2);

            ParallelFor(column_region, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int ii = amrex::min(amrex::max(i,periodic_domain_lo.x),periodic_domain_hi.x);
                    ii = amrex::min(amrex::max(ii,height_lo.x),height_hi.x);
                int jj = amrex::min(amrex::max(j,periodic_domain_lo.y),periodic_domain_hi.y);
                    jj = amrex::min(amrex::max(jj,height_lo.y),height_hi.y);

                Real metric_xi   = Evaluate_Metric_xi_AtJface  (ii, jj, k0, dxInv, z_phys_nd);
                Real metric_eta  = Evaluate_Metric_eta_AtJface (ii, jj, k0, dxInv, z_phys_nd);
                Real metric_zeta = Evaluate_Metric_zeta_AtJface(ii, jj, k0, dxInv, z_phys_nd);

                int im = amrex::min(amrex::max(ii,map_factor_lo.x),map_factor_hi.x);
                int jm = amrex::min(amrex::max(jj,map_factor_lo.y),map_factor_hi.y);
                Real mfx = (mf_x) ? mf_x(im,jm,0) : one;
                Real mfy = (mf_y) ? mf_y(im,jm,0) : one;
                Real slope_x = mfx * metric_xi;
                Real slope_y = mfy * metric_eta;

                Real CellDiffX, CellDiffY;
                if ( i < dom_lo.x-1 || i > dom_hi.x+1 || (i+1 > region_hi.x && i-1 < region_lo.x) ) {
                    CellDiffX = zero;
                } else if (i+1 > region_hi.x) {
                    CellDiffX =       dxInv[0] * (dest_arr(i  ,j,k0) - dest_arr(i-1,j,k0));
                } else if (i-1 < region_lo.x) {
                    CellDiffX =       dxInv[0] * (dest_arr(i+1,j,k0) - dest_arr(i  ,j,k0));
                } else {
                    CellDiffX = half_value * dxInv[0] * (dest_arr(i+1,j,k0) - dest_arr(i-1,j,k0));
                }

                 if ( j < dom_lo.y-1 || j > dom_hi.y+1 || (j+1 > region_hi.y && j-1 < region_lo.y) ) {
                    CellDiffY = zero;
                } else if (j+1 > region_hi.y) {
                    CellDiffY =       dxInv[1] * (dest_arr(i,j  ,k0) - dest_arr(i,j-1,k0));
                } else if (j-1 < region_lo.y) {
                    CellDiffY =       dxInv[1] * (dest_arr(i,j+1,k0) - dest_arr(i,j  ,k0));
                } else {
                    CellDiffY = half_value * dxInv[1] * (dest_arr(i,j+1,k0) - dest_arr(i,j-1,k0));
                }

                Real terrain_weight =  metric_zeta / ( slope_x*slope_x + slope_y*slope_y + one );

                dest_arr(i,j,k) -= dz * terrain_weight * ( mfx * slope_x * CellDiffX + mfy * slope_y * CellDiffY );
            });
        }
    }
    Gpu::streamSynchronize();
}

namespace {

struct WindOmegaBounds { int ilo, ihi, jlo, jhi, klo, khi; };

WindOmegaBounds
wind_omega_bounds (const Array4<Real const>& u, const Array4<Real const>& v,
                  const Array4<Real const>& map_factor_u, const Array4<Real const>& mf_v,
                  const Array4<Real const>& z_node_heights)
{
    const auto ul = lbound(u),    uh = ubound(u),    vl = lbound(v),    vh = ubound(v);
    const auto ml = lbound(map_factor_u), mh = ubound(map_factor_u), nl = lbound(mf_v), nh = ubound(mf_v);
    const auto zl = lbound(z_node_heights), zh = ubound(z_node_heights);
    WindOmegaBounds r;
    r.ilo = std::max({ul.x, vl.x, ml.x, nl.x, zl.x + 2});
    r.ihi = std::min({uh.x - 1, vh.x, mh.x - 1, nh.x, zh.x - 3});
    r.jlo = std::max({ul.y, vl.y, ml.y, nl.y, zl.y + 2});
    r.jhi = std::min({uh.y, vh.y - 1, mh.y, nh.y - 1, zh.y - 3});
    r.klo = std::max({ul.z + 1, vl.z + 1, zl.z});
    r.khi = std::min({uh.z, vh.z, zh.z});
    if (ul.z <= 0 && vl.z <= 0 && zl.z <= 0) { r.klo = std::min(r.klo, 0); }
    return r;
}

}


void AtmSimBoundaryFiller_w::fill_lateral_wind_w (const Array4<Real      >& dest_arr,
                                                const Array4<Real const>& wind_u_arr,
                                                const Array4<Real const>& wind_v_arr,
                                                const Box& bx, const Box& domain,
                                                const Array4<Real const>& map_factor_u,
                                                const Array4<Real const>& mf_v,
                                                const Array4<Real const>& z_phys_nd,
                                                const GpuArray<Real,AMREX_SPACEDIM> dxInv,
                                                TerrainKind terrain_mode, int bccomp,
                                                const double  )
{
    BL_PROFILE_VAR("fill_lateral_wind_w()",fill_lateral_wind_w);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);

    const auto& wind_u_lo = lbound(wind_u_arr);
    const auto& wind_u_hi = ubound(wind_u_arr);
    const auto& wind_v_lo = lbound(wind_v_arr);
    const auto& wind_v_hi = ubound(wind_v_arr);
    const WindOmegaBounds wr = wind_omega_bounds(wind_u_arr, wind_v_arr, map_factor_u, mf_v, z_phys_nd);

    Vector<BCRec> bc_recs_w(1);
    setBC(enclosedCells(bx), domain, bccomp, 0, 1, m_domain_bc_records, bc_recs_w);

    bool uses_fitted_terrain = ( (terrain_mode == TerrainKind::StaticConforming) ||
                                         (terrain_mode == TerrainKind::DeformingMesh) );


    Gpu::DeviceVector<BCRec> bc_recs_w_dev(1);
    Gpu::copyAsync(Gpu::hostToDevice, bc_recs_w.begin(), bc_recs_w.end(), bc_recs_w_dev.begin());
    const BCRec* bc_dev_w = bc_recs_w_dev.data();

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>,1> dirichlet_vals_d;

    for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
        dirichlet_vals_d[0][ori] = m_bc_fixed_vals[bccomp][ori];
    }

    GeometryData const& geomdata = m_geom.data();
    bool wraps_x = geomdata.isPeriodic(0);
    bool cyclic_in_y = geomdata.isPeriodic(1);

    FArrayBox height_tendency_fab;

    if (!wraps_x)
    {
        Real* wind_w_bc_ptr = m_zvel_bc_data;
        Box box_xlo(bx);  box_xlo.setBig  (0,dom_lo.x-1);
        Box box_xhi(bx);  box_xhi.setSmall(0,dom_hi.x+1);
        ParallelFor(box_xlo, box_xhi,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_i = 2*dom_lo.x - 1 - i;
                if ( (bc_dev_w[0].lo(0) == AtmSimBCType::ext_dir) ||
                     (bc_dev_w[0].lo(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_lo.x,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) >= zero) )
                {
                    dest_arr(i,j,k) = (wind_w_bc_ptr) ? wind_w_bc_ptr[k] : dirichlet_vals_d[0][0];
                    if (uses_fitted_terrain) {
                        int wi = Clamp(i,wr.ilo,wr.ihi), wj = Clamp(j,wr.jlo,wr.jhi), wk = Clamp(k,wr.klo,wr.khi);
                        dest_arr(i,j,k) = OmegaToWind(wi,wj,wk,dest_arr(i,j,k),
                                                     wind_u_arr,wind_v_arr,
                                                     map_factor_u,mf_v,z_phys_nd,dxInv);
                    }
                } else if (bc_dev_w[0].lo(0) == AtmSimBCType::foextrap ||
                           bc_dev_w[0].lo(0) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(dom_lo.x,j,k);
                } else if (bc_dev_w[0].lo(0) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(dom_lo.x,j,k);
                } else if (bc_dev_w[0].lo(0) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(mirror_i,j,k);
                } else if (bc_dev_w[0].lo(0) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(mirror_i,j,k);
                } else if (bc_dev_w[0].lo(0) == AtmSimBCType::hoextrap) {
                    Real d = static_cast<Real>(dom_lo.x - i);
                    dest_arr(i,j,k) = (one + d)*dest_arr(dom_lo.x,j,k) - d*dest_arr(dom_lo.x+1,j,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_i = 2*dom_hi.x + 1 - i;
                if ( (bc_dev_w[0].hi(0) == AtmSimBCType::ext_dir) ||
                     (bc_dev_w[0].hi(0) == AtmSimBCType::ext_dir_flow_aware && wind_u_arr(dom_hi.x+1,Clamp(j,wind_u_lo.y,wind_u_hi.y),Clamp(k,wind_u_lo.z,wind_u_hi.z)) <= zero) )
                {
                    dest_arr(i,j,k) = (wind_w_bc_ptr) ? wind_w_bc_ptr[k] : dirichlet_vals_d[0][3];
                    if (uses_fitted_terrain) {
                        int wi = Clamp(i,wr.ilo,wr.ihi), wj = Clamp(j,wr.jlo,wr.jhi), wk = Clamp(k,wr.klo,wr.khi);
                        dest_arr(i,j,k) = OmegaToWind(wi,wj,wk,dest_arr(i,j,k),
                                                     wind_u_arr,wind_v_arr,
                                                     map_factor_u,mf_v,z_phys_nd,dxInv);
                    }
                } else if (bc_dev_w[0].hi(0) == AtmSimBCType::foextrap ||
                           bc_dev_w[0].hi(0) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(dom_hi.x,j,k);
                } else if (bc_dev_w[0].hi(0) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(dom_hi.x,j,k);
                } else if (bc_dev_w[0].hi(0) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(mirror_i,j,k);
                } else if (bc_dev_w[0].hi(0) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(mirror_i,j,k);
                } else if (bc_dev_w[0].hi(0) == AtmSimBCType::hoextrap) {
                    Real d = static_cast<Real>(i - dom_hi.x);
                    dest_arr(i,j,k) = (one + d)*dest_arr(dom_hi.x,j,k) - d*dest_arr(dom_hi.x-1,j,k);
                }
            }
        );
    }

    if (!cyclic_in_y)
    {
        Real* wind_w_bc_ptr = m_zvel_bc_data;
        Box box_ylo(bx);  box_ylo.setBig  (1,dom_lo.y-1);
        Box box_yhi(bx);  box_yhi.setSmall(1,dom_hi.y+1);
        ParallelFor(box_ylo, box_yhi,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_j = 2*dom_lo.y - 1 - j;
                if ( (bc_dev_w[0].lo(1) == AtmSimBCType::ext_dir) ||
                     (bc_dev_w[0].lo(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_lo.y,Clamp(k,wind_v_lo.z,wind_v_hi.z)) >= zero) )
                {
                    dest_arr(i,j,k) = (wind_w_bc_ptr) ? wind_w_bc_ptr[k] : dirichlet_vals_d[0][1];
                    if (uses_fitted_terrain) {
                        int wi = Clamp(i,wr.ilo,wr.ihi), wj = Clamp(j,wr.jlo,wr.jhi), wk = Clamp(k,wr.klo,wr.khi);
                        dest_arr(i,j,k) = OmegaToWind(wi,wj,wk,dest_arr(i,j,k),
                                                     wind_u_arr,wind_v_arr,
                                                     map_factor_u,mf_v,z_phys_nd,dxInv);
                    }
                } else if (bc_dev_w[0].lo(1) == AtmSimBCType::foextrap ||
                           bc_dev_w[0].lo(1) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_lo.y,k);
                } else if (bc_dev_w[0].lo(1) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_lo.y,k);
                } else if (bc_dev_w[0].lo(1) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,mirror_j,k);
                } else if (bc_dev_w[0].lo(1) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,mirror_j,k);
                } else if (bc_dev_w[0].lo(1) == AtmSimBCType::hoextrap) {
                    Real d = static_cast<Real>(dom_lo.y - j);
                    dest_arr(i,j,k) = (one + d)*dest_arr(i,dom_lo.y,k) - d*dest_arr(i,dom_lo.y+1,k);
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int mirror_j =  2*dom_hi.y + 1 - j;
                if ( (bc_dev_w[0].hi(1) == AtmSimBCType::ext_dir) ||
                     (bc_dev_w[0].hi(1) == AtmSimBCType::ext_dir_flow_aware && wind_v_arr(Clamp(i,wind_v_lo.x,wind_v_hi.x),dom_hi.y+1,Clamp(k,wind_v_lo.z,wind_v_hi.z)) <= zero) )
                {
                    dest_arr(i,j,k) = (wind_w_bc_ptr) ? wind_w_bc_ptr[k] : dirichlet_vals_d[0][4];
                    if (uses_fitted_terrain) {
                        int wi = Clamp(i,wr.ilo,wr.ihi), wj = Clamp(j,wr.jlo,wr.jhi), wk = Clamp(k,wr.klo,wr.khi);
                        dest_arr(i,j,k) = OmegaToWind(wi,wj,wk,dest_arr(i,j,k),
                                                     wind_u_arr,wind_v_arr,
                                                     map_factor_u,mf_v,z_phys_nd,dxInv);
                    }
                } else if (bc_dev_w[0].hi(1) == AtmSimBCType::foextrap ||
                           bc_dev_w[0].hi(1) == AtmSimBCType::ext_dir_flow_aware) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_hi.y,k);
                } else if (bc_dev_w[0].hi(1) == AtmSimBCType::open) {
                    dest_arr(i,j,k) =  dest_arr(i,dom_hi.y,k);
                } else if (bc_dev_w[0].hi(1) == AtmSimBCType::reflect_even) {
                    dest_arr(i,j,k) =  dest_arr(i,mirror_j,k);
                } else if (bc_dev_w[0].hi(1) == AtmSimBCType::reflect_odd) {
                    dest_arr(i,j,k) = -dest_arr(i,mirror_j,k);
                } else if (bc_dev_w[0].hi(1) == AtmSimBCType::hoextrap) {
                    Real d = static_cast<Real>(j - dom_hi.y);
                    dest_arr(i,j,k) = (one + d)*dest_arr(i,dom_hi.y,k) - d*dest_arr(i,dom_hi.y-1,k);
                }
            });
    }
    Gpu::streamSynchronize();
}


void AtmSimBoundaryFiller_w::fill_vertical_wind_w (const Array4<Real>& dest_arr,
                                                 const Array4<Real const>& wind_u_arr,
                                                 const Array4<Real const>& wind_v_arr,
                                                 const Box& bx, const Box& domain,
                                                 const Array4<Real const>& map_factor_u,
                                                 const Array4<Real const>& mf_v,
                                                 const Array4<Real const>& z_phys_nd,
                                                 const GpuArray<Real,AMREX_SPACEDIM> dxInv,
                                                 int bc_index_u, int bc_index_v, int bc_index_w,
                                                 TerrainKind terrain_mode,
                                                 const double  )
{
    BL_PROFILE_VAR("fill_vertical_wind_w()",fill_vertical_wind_w);
    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);
    const WindOmegaBounds wr = wind_omega_bounds(wind_u_arr, wind_v_arr, map_factor_u, mf_v, z_phys_nd);


    Vector<BCRec> bc_recs_u(1), bc_recs_v(1), bc_recs_w(1);
    setBC(enclosedCells(bx), domain, bc_index_u, 0, 1, m_domain_bc_records, bc_recs_u);
    setBC(enclosedCells(bx), domain, bc_index_v, 0, 1, m_domain_bc_records, bc_recs_v);
    setBC(enclosedCells(bx), domain, bc_index_w, 0, 1, m_domain_bc_records, bc_recs_w);

    const BCRec* bc_host_u = bc_recs_u.data();
    const BCRec* bc_host_v = bc_recs_v.data();
    const BCRec* bc_host_w = bc_recs_w.data();

    bool uses_fitted_terrain = ( (terrain_mode == TerrainKind::StaticConforming) ||
                                         (terrain_mode == TerrainKind::DeformingMesh) );
    bool terrain_motion_on = (terrain_mode == TerrainKind::DeformingMesh);

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>,1> dirichlet_vals_d;

    for (int ori = 0; ori < 2*AMREX_SPACEDIM; ori++) {
        dirichlet_vals_d[0][ori] = m_bc_fixed_vals[bc_index_w][ori];
    }


    if (terrain_motion_on)
    {

    } else if (uses_fitted_terrain) {

        if (m_lev == 0) {
            AMREX_ALWAYS_ASSERT( (bc_host_u[0].lo(2) == AtmSimBCType::ext_dir && bc_host_v[0].lo(2) == AtmSimBCType::ext_dir) ||
                                 (bc_host_u[0].lo(2) != AtmSimBCType::ext_dir && bc_host_v[0].lo(2) != AtmSimBCType::ext_dir) );
        } else {
        }
        if (bx.smallEnd(2) == dom_lo.z) {
            ParallelFor(makeSlab(bx,2,dom_lo.z), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                int wi = Clamp(i,wr.ilo,wr.ihi), wj = Clamp(j,wr.jlo,wr.jhi), wk = Clamp(k,wr.klo,wr.khi);
                dest_arr(i,j,k) = OmegaToWind(wi,wj,wk,dirichlet_vals_d[0][2],
                                             wind_u_arr,wind_v_arr,
                                             map_factor_u,mf_v,z_phys_nd,dxInv);
            });
        }

    } else {
        if (bx.smallEnd(2) == dom_lo.z) {
            ParallelFor(makeSlab(bx,2,dom_lo.z), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
               dest_arr(i,j,k) = dirichlet_vals_d[0][2];
            });
        }
    }


    if (bx.bigEnd(2) == dom_hi.z+1) {
        if (bc_host_w[0].hi(2) == AtmSimBCType::ext_dir) {
            ParallelFor(makeSlab(bx,2,dom_hi.z+1), [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (uses_fitted_terrain) {
                    int wi = Clamp(i,wr.ilo,wr.ihi), wj = Clamp(j,wr.jlo,wr.jhi), wk = Clamp(k,wr.klo,wr.khi);
                    dest_arr(i,j,k) = OmegaToWind(wi,wj,wk,dirichlet_vals_d[0][5],
                                                 wind_u_arr,wind_v_arr,
                                                 map_factor_u,mf_v,z_phys_nd,dxInv);
                } else {
                    dest_arr(i,j,k) = dirichlet_vals_d[0][5];
                }
            });
        } else if (bc_host_w[0].hi(2) == AtmSimBCType::neumann_int) {
            ParallelFor(makeSlab(bx,2,dom_hi.z+1), [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                dest_arr(i,j,k) = (Real(4.0)*dest_arr(i,j,dom_hi.z) - dest_arr(i,j,dom_hi.z-1))/three;
            });
        }
    }
    Gpu::streamSynchronize();
}
