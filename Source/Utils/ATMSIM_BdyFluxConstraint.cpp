#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>

#include <ATMSIM_Utils.H>

using namespace amrex;

static void
weight_bdy_normal_rho (const MultiFab& rho0,
                          FArrayBox& bdy_face_data,
                          const int dir,
                          const Box& domain,
                          const Vector<BCRec>& domain_bc_list_h,
                          const bool mult_by_base_rho)
{
    AMREX_ALWAYS_ASSERT(bdy_face_data.nComp() == 1);

    FArrayBox bdy_scratch(bdy_face_data.box(), 1, The_Managed_Arena());
    bdy_scratch.template setVal<RunOn::Device>(zero);

    const BCRec* bc_host_ptr = domain_bc_list_h.data();
    const int domlo = domain.smallEnd(dir);
    const int domhi = domain.bigEnd(dir) + 1;
    const int bc_lo = bc_host_ptr[BoundaryFieldIds::state_bc].lo(dir);
    const int bc_hi = bc_host_ptr[BoundaryFieldIds::state_bc].hi(dir);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(rho0,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx = amrex::surroundingNodes(mfi.tilebox(), dir);
        if (bx.bigEnd(dir) != domhi) { bx.growHi(dir, -1); }
        bx &= bdy_face_data.box();
        if (!bx.ok()) { continue; }

        const Array4<const Real>& base_rho_arr = rho0.const_array(mfi);
        const Array4<const Real>& edge_arr  = bdy_face_data.const_array();
        const Array4<Real>&       tmp_arr  = bdy_scratch.array();


        if (dir == 0) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const Real bdy_normal_val = edge_arr(i,j,k);
                const bool at_xlo_inflow =
                    (i == domlo) &&
                    ((bc_lo == AtmSimBCType::ext_dir) ||
                     (bc_lo == AtmSimBCType::ext_dir_flow_aware && bdy_normal_val >= zero));
                const bool at_xhi_inflow =
                    (i == domhi) &&
                    ((bc_hi == AtmSimBCType::ext_dir) ||
                     (bc_hi == AtmSimBCType::ext_dir_flow_aware && bdy_normal_val <= zero));

                Real fac;
                if (at_xlo_inflow) {
                    fac = base_rho_arr(i-1,j,k,ConsDensity_comp);
                } else if (at_xhi_inflow) {
                    fac = base_rho_arr(i,j,k,ConsDensity_comp);
                } else {
                    fac = Real(0.5) * (base_rho_arr(i,j,k,ConsDensity_comp) + base_rho_arr(i-1,j,k,ConsDensity_comp));
                }
                tmp_arr(i,j,k) = mult_by_base_rho ? bdy_normal_val * fac : bdy_normal_val / fac;
            });
        } else {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const Real bdy_normal_val = edge_arr(i,j,k);
                const bool at_ylo_inflow =
                    (j == domlo) &&
                    ((bc_lo == AtmSimBCType::ext_dir) ||
                     (bc_lo == AtmSimBCType::ext_dir_flow_aware && bdy_normal_val >= zero));
                const bool at_yhi_inflow =
                    (j == domhi) &&
                    ((bc_hi == AtmSimBCType::ext_dir) ||
                     (bc_hi == AtmSimBCType::ext_dir_flow_aware && bdy_normal_val <= zero));

                Real fac;
                if (at_ylo_inflow) {
                    fac = base_rho_arr(i,j-1,k,ConsDensity_comp);
                } else if (at_yhi_inflow) {
                    fac = base_rho_arr(i,j,k,ConsDensity_comp);
                } else {
                    fac = Real(0.5) * (base_rho_arr(i,j,k,ConsDensity_comp) + base_rho_arr(i,j-1,k,ConsDensity_comp));
                }
                tmp_arr(i,j,k) = mult_by_base_rho ? bdy_normal_val * fac : bdy_normal_val / fac;
            });
        }
    }

    ParallelAllReduce::Sum(bdy_scratch.dataPtr(), bdy_scratch.size(), ParallelContext::CommunicatorAll());
    bdy_face_data.template copy<RunOn::Device>(bdy_scratch, 0, 0, 1);
}

static void
scale_bdy_outflow_face (FArrayBox& bdy_face_data,
                             const int dir,
                             const bool at_low_face,
                             const Box& domain,
                             const Real outflow_scale,
                             const int n)
{
    const int bndry = at_low_face ? domain.smallEnd(dir) + n : domain.bigEnd(dir)+1 - n;
    Box bx = bdy_face_data.box();

    if (bx.smallEnd(dir) > bndry || bx.bigEnd(dir) < bndry) {
        return;
    }

    bx.setRange(dir, bndry);
    bx.grow(1-dir, -n);

    const Array4<Real>& edge_arr = bdy_face_data.array();


    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        if ((at_low_face && edge_arr(i,j,k) < zero) ||
           (!at_low_face && edge_arr(i,j,k) > zero)) {
            edge_arr(i,j,k) *= outflow_scale;
        }
    });
}

void tally_bdy_fluxes (FArrayBox& face_data_xlo, FArrayBox& face_data_xhi,
                                 FArrayBox& face_data_ylo, FArrayBox& face_data_yhi,
                                 Array<MultiFab*, AMREX_SPACEDIM>& face_areas,
                                 const iMultiFab& face_mask_x, const iMultiFab& face_mask_y,
                                 const Geometry& geom,
                                 Real& boundary_mass_in, Real& outflow_total,
                                 const int n)
{
    BL_PROFILE_VAR("tally_bdy_fluxes()", bdyFluxProfile);

    boundary_mass_in = zero, outflow_total = zero;

    const Box domain = geom.Domain();
    const auto& domlo = lbound(domain);
    const auto& domhi = ubound(domain);

    const Real* a_dx = geom.CellSize();
    const Real face_len_x = a_dx[1];
    const Real face_len_y = a_dx[0];

    IntVect ngrow = {0,0,0};

    const auto& edge_data_xlo = face_data_xlo.const_array();
    const auto& edge_data_xhi = face_data_xhi.const_array();
    auto const& face_area_x = face_areas[0]->const_arrays();
    auto const& mx     = face_mask_x.const_arrays();
    boundary_mass_in += face_len_x *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_areas[0], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if (mx[box_no](i,j,k) == 0) { return { zero }; }
            if ( (i == domlo.x + n) && (j >= domlo.y+n && j<= domhi.y-n) && edge_data_xlo(i,j,k) > zero) {
                return { std::abs(edge_data_xlo(i,j,k)) * face_area_x[box_no](i,j,k) };
            } else if ( (i == domhi.x+1 - n) && (j >= domlo.y+n && j<= domhi.y-n) && edge_data_xhi(i,j,k) < zero) {
                return { std::abs(edge_data_xhi(i,j,k)) * face_area_x[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    outflow_total += face_len_x *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_areas[0], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if (mx[box_no](i,j,k) == 0) { return { zero }; }
            if (i == (domlo.x + n) && (j >= domlo.y+n && j<= domhi.y-n) && edge_data_xlo(i,j,k) < zero) {
                return { std::abs(edge_data_xlo(i,j,k)) * face_area_x[box_no](i,j,k) };
            } else if ( (i == domhi.x+1 - n) && (j >= domlo.y+n && j<= domhi.y-n) && edge_data_xhi(i,j,k) > zero) {
                return { std::abs(edge_data_xhi(i,j,k)) * face_area_x[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    const auto& edge_data_ylo = face_data_ylo.const_array();
    const auto& edge_data_yhi = face_data_yhi.const_array();
    auto const& face_area_y = face_areas[1]->const_arrays();
    auto const& my     = face_mask_y.const_arrays();
    boundary_mass_in += face_len_y *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_areas[1], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if (my[box_no](i,j,k) == 0) { return { zero }; }
            if ( (j == domlo.y + n) && (i >= domlo.x+n && i<= domhi.x-n) && edge_data_ylo(i,j,k) > zero) {
                return { std::abs(edge_data_ylo(i,j,k)) * face_area_y[box_no](i,j,k) };
            } else if ( (j == domhi.y+1 - n) && (i >= domlo.x+n && i<= domhi.x-n) && edge_data_yhi(i,j,k) < zero) {
                return { std::abs(edge_data_yhi(i,j,k)) * face_area_y[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    outflow_total += face_len_y *
        ParReduce(TypeList<ReduceOpSum>{},
                  TypeList<Real>{},
                  *face_areas[1], ngrow,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k)
            noexcept -> GpuTuple<Real>
        {
            if (my[box_no](i,j,k) == 0) { return { zero }; }
            if ( (j == domlo.y + n) && (i >= domlo.x+n && i<= domhi.x-n) && edge_data_ylo(i,j,k) < zero) {
                return { std::abs(edge_data_ylo(i,j,k)) * face_area_y[box_no](i,j,k) };
            } else if ( (j == domhi.y+1 - n) && (i >= domlo.x+n && i<= domhi.x-n) && edge_data_yhi(i,j,k) > zero) {
                return { std::abs(edge_data_yhi(i,j,k)) * face_area_y[box_no](i,j,k) };
            } else {
                return { zero };
            }
        });

    ParallelDescriptor::ReduceRealSum(boundary_mass_in);
    ParallelDescriptor::ReduceRealSum(outflow_total);
}

void balanceInOutFlux_bdy (const MultiFab& rho0,
                                  FArrayBox& face_data_xlo,
                                  FArrayBox& face_data_xhi,
                                  FArrayBox& face_data_ylo,
                                  FArrayBox& face_data_yhi,
                                  Array<MultiFab*, AMREX_SPACEDIM>& face_areas,
                                  const Geometry& geom,
                                  const Vector<BCRec>& domain_bc_list_h)
{
    BL_PROFILE_VAR("balanceInOutFlux_bdy()", bdyBalanceProfile);

#ifdef AMREX_USE_FLOAT
    Real tiny_flux = Real(1.e-6);
#else
    Real tiny_flux = Real(1.e-8);
#endif

    Box domain(geom.Domain());

    bool mult_by_base_rho = true;
    weight_bdy_normal_rho(rho0, face_data_xlo, 0, domain, domain_bc_list_h, mult_by_base_rho);
    weight_bdy_normal_rho(rho0, face_data_xhi, 0, domain, domain_bc_list_h, mult_by_base_rho);
    weight_bdy_normal_rho(rho0, face_data_ylo, 1, domain, domain_bc_list_h, mult_by_base_rho);
    weight_bdy_normal_rho(rho0, face_data_yhi, 1, domain, domain_bc_list_h, mult_by_base_rho);

    int width =face_data_xlo.box().length(0);
    AMREX_ASSERT(width == face_data_xhi.box().length(0));
    AMREX_ASSERT(width == face_data_ylo.box().length(1));
    AMREX_ASSERT(width == face_data_yhi.box().length(1));

    auto face_mask_x = OwnerMask(*face_areas[0], geom.periodicity());
    auto face_mask_y = OwnerMask(*face_areas[1], geom.periodicity());

    for (int n = 0; n < width; n++)
    {
        Real boundary_mass_in = zero, outflow_total = zero;
        tally_bdy_fluxes(face_data_xlo, face_data_xhi,
                                   face_data_ylo, face_data_yhi,
                                   face_areas, *face_mask_x, *face_mask_y, geom, boundary_mass_in, outflow_total, n);


        if ((boundary_mass_in > tiny_flux) && (outflow_total < tiny_flux)) {
            Abort("Cannot enforce solvability on bdy_data, no outflow from the direction dependent boundaries");
        } else if ((boundary_mass_in < tiny_flux) && (outflow_total < tiny_flux)) {
        } else {
            const Real outflow_scale = boundary_mass_in/outflow_total;

            scale_bdy_outflow_face(face_data_xlo, 0, true , domain, outflow_scale, n);
            scale_bdy_outflow_face(face_data_xhi, 0, false, domain, outflow_scale, n);
            scale_bdy_outflow_face(face_data_ylo, 1, true , domain, outflow_scale, n);
            scale_bdy_outflow_face(face_data_yhi, 1, false, domain, outflow_scale, n);

        }
    }

    mult_by_base_rho = false;
    weight_bdy_normal_rho(rho0, face_data_xlo, 0, domain, domain_bc_list_h, mult_by_base_rho);
    weight_bdy_normal_rho(rho0, face_data_xhi, 0, domain, domain_bc_list_h, mult_by_base_rho);
    weight_bdy_normal_rho(rho0, face_data_ylo, 1, domain, domain_bc_list_h, mult_by_base_rho);
    weight_bdy_normal_rho(rho0, face_data_yhi, 1, domain, domain_bc_list_h, mult_by_base_rho);
}
