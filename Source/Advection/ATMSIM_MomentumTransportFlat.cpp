#include "AMReX_BCRec.H"
#include "AtmSim_Advection.H"
#include "AtmSim_MomentumFaceFluxes.H"
#include "ATMSIM_EMBBOUND.H"

using namespace amrex;

static void
dispatch_vertical_flux_divergence (const AdvectionMethod horiz_transport_kind,
                                   const Box& bxx, const Box& bxy, const Box& bxz,
                                   const Array4<      Real>& x_momentum_tendency,
                                   const Array4<      Real>& y_momentum_tendency,
                                   const Array4<      Real>& z_momentum_tendency,
                                   const Array4<const Real>& x_momentum_arr,
                                   const Array4<const Real>& y_momentum_arr,
                                   const Array4<const Real>& omega,
                                   const Array4<const Real>& u,
                                   const Array4<const Real>& v,
                                   const Array4<const Real>& w,
                                   const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                   const Gpu::DeviceVector<Real>& stretch_dz_dev,
                                   const Array4<const Real>& mf_scale_x,
                                   const Array4<const Real>& inv_map_scale_ux,
                                   const Array4<const Real>& inv_map_scale_vx,
                                   const Array4<const Real>& mf_scale_y,
                                   const Array4<const Real>& inv_map_scale_uy,
                                   const Array4<const Real>& inv_map_scale_vy,
                                   const Real horiz_upwind_frac,
                                   const Real vert_upwind_frac,
                                   const AdvectionMethod vert_transport_kind,
                                   const int z_face_lo, const int z_face_hi)
{
    if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd) {
            MomentumFluxDivergenceVert_N<CENTRAL2>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                reciprocalSpacing, stretch_dz_dev,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Upwind_Order3) {
            MomentumFluxDivergenceVert_N<BIASED3>(bxx, bxy, bxz,
                                              x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                              x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                              reciprocalSpacing, stretch_dz_dev,
                                              mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                              mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                              horiz_upwind_frac, vert_upwind_frac,
                                              vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Central_Order4) {
            MomentumFluxDivergenceVert_N<CENTRAL4>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                reciprocalSpacing, stretch_dz_dev,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Upwind_Quintic) {
            MomentumFluxDivergenceVert_N<BIASED5>(bxx, bxy, bxz,
                                              x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                              x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                              reciprocalSpacing, stretch_dz_dev,
                                              mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                              mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                              horiz_upwind_frac, vert_upwind_frac,
                                              vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Symmetric_6th) {
            MomentumFluxDivergenceVert_N<CENTRAL6>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                reciprocalSpacing, stretch_dz_dev,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Weno_Order3) {
            MomentumFluxDivergenceVert_N<NONOSCIL3>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                            reciprocalSpacing, stretch_dz_dev,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Weno_Order3Z) {
            MomentumFluxDivergenceVert_N<NONOSCIL_Z3>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                            reciprocalSpacing, stretch_dz_dev,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Weno_Order3Mapped) {
            MomentumFluxDivergenceVert_N<NONOSCIL_MZQ3>(bxx, bxy, bxz,
                                                x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                                x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                                reciprocalSpacing, stretch_dz_dev,
                                                mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                                mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                                horiz_upwind_frac, vert_upwind_frac,
                                                vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Nonosc_5) {
            MomentumFluxDivergenceVert_N<NONOSCIL5>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                            reciprocalSpacing, stretch_dz_dev,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Nonosc_5Z) {
            MomentumFluxDivergenceVert_N<NONOSCIL_Z5>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                            reciprocalSpacing, stretch_dz_dev,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Nonosc_7) {
            MomentumFluxDivergenceVert_N<NONOSCIL7>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                            reciprocalSpacing, stretch_dz_dev,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
    } else if (horiz_transport_kind == AdvectionMethod::Nonosc_7Z) {
            MomentumFluxDivergenceVert_N<NONOSCIL_Z7>(bxx, bxy, bxz,
                                            x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                            x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                            reciprocalSpacing, stretch_dz_dev,
                                            mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                            mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                            horiz_upwind_frac, vert_upwind_frac,
                                            vert_transport_kind, z_face_lo, z_face_hi);
    } else {
        AMREX_ASSERT_WITH_MESSAGE(false, "Unknown advection scheme!");
    }
}

void
TransportTendencyForMom (const MFIter& mfi,
                    const Box& bxx, const Box& bxy, const Box& bxz,
                    const Vector<Box>& x_face_grown_boxes,
                    const Vector<Box>& y_face_grown_boxes,
                    const Vector<Box>& z_face_grown_boxes,
                    const Array4<      Real>& x_momentum_tendency,
                    const Array4<      Real>& y_momentum_tendency,
                    const Array4<      Real>& z_momentum_tendency,
                    const Array4<const Real>& cell_values,
                    const Array4<const Real>& u,
                    const Array4<const Real>& v,
                    const Array4<const Real>& w,
                    const Array4<const Real>& x_momentum_arr,
                    const Array4<const Real>& y_momentum_arr,
                    const Array4<const Real>& omega,
                    const Array4<const Real>& z_node_heights,
                    const Array4<const Real>& ax,
                    const Array4<const Real>& ay,
                    const Array4<const Real>& az,
                    const Array4<const Real>& detJ,
                          Gpu::DeviceVector<Real>& stretch_dz_dev,
                    const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                    const Array4<const Real>& mf_scale_x,
                    const Array4<const Real>& mapfac_ux,
                    const Array4<const Real>& mf_v_xface,
                    const Array4<const Real>& mf_scale_y,
                    const Array4<const Real>& mf_u_yface,
                    const Array4<const Real>& mapfac_vy,
                    const AdvectionMethod horiz_transport_kind,
                    const AdvectionMethod vert_transport_kind,
                    const Real horiz_upwind_frac,
                    const Real vert_upwind_frac,
                    MeshType& grid_kind,
                    TerrainKind& terrain_mode,
                    const eb_& ebfact,
                          GpuArray<Array4<Real>, AMREX_SPACEDIM>& u_face_flux_arr,
                          GpuArray<Array4<Real>, AMREX_SPACEDIM>& v_face_flux_arr,
                          GpuArray<Array4<Real>, AMREX_SPACEDIM>& w_face_flux_arr,
                    const Vector<iMultiFab>& phys_boundary_mask,
                    const bool already_on_centroids,
                    const int z_face_lo, const int z_face_hi,
                    const Box& domain,
                    const BCRec* bc_host_ptr)
{
    BL_PROFILE_VAR("TransportTendencyForMom", TransportTendencyForMom);

    AMREX_ALWAYS_ASSERT(bxz.smallEnd(2) > 0 || z_face_lo < domain.smallEnd(2));

    const bool on_fitted_terrain = ( terrain_mode == TerrainKind::StaticConforming ||
                                             terrain_mode == TerrainKind::DeformingMesh);

    if (grid_kind == MeshType::UniformSpacing && terrain_mode != TerrainKind::EB)
    {
        TransportTendencyForMom_ConstantDz(bxx, bxy, bxz,
                                      x_momentum_tendency, y_momentum_tendency, z_momentum_tendency, u, v, w,
                                      x_momentum_arr, y_momentum_arr, omega,
                                      reciprocalSpacing, stretch_dz_dev,
                                      mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy,
                                      horiz_transport_kind, vert_transport_kind,
                                      horiz_upwind_frac, vert_upwind_frac,
                                      terrain_mode, z_face_lo, z_face_hi);
    }
    else if (grid_kind == MeshType::GradedSpacing && terrain_mode != TerrainKind::EB)
    {
        TransportTendencyForMom_GradedDz(bxx, bxy, bxz,
                                       x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                       u, v, w, x_momentum_arr, y_momentum_arr, omega,
                                       reciprocalSpacing, stretch_dz_dev,
                                       mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy,
                                       horiz_transport_kind, vert_transport_kind,
                                       horiz_upwind_frac, vert_upwind_frac,
                                       z_face_lo, z_face_hi);
    }
    else if ( terrain_mode == TerrainKind::EB)
    {
        TransportTendencyForMom_Embedded(mfi, bxx, bxy, bxz, x_face_grown_boxes, y_face_grown_boxes, z_face_grown_boxes,
                              x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                              u, v, w,
                              x_momentum_arr, y_momentum_arr, omega,
                              reciprocalSpacing,
                              mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy,
                              horiz_transport_kind, vert_transport_kind,
                              horiz_upwind_frac, vert_upwind_frac,
                              ebfact, u_face_flux_arr, v_face_flux_arr, w_face_flux_arr,
                              phys_boundary_mask, already_on_centroids,
                              z_face_lo, z_face_hi, domain);
    }
    else
    {
        AMREX_ALWAYS_ASSERT(on_fitted_terrain);
        TransportTendencyForMom_Curvilinear(bxx, bxy, bxz,
                              x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                              u, v, w,
                              x_momentum_arr, y_momentum_arr, omega,
                              z_node_heights, ax, ay, az, detJ,
                              reciprocalSpacing,
                              mf_scale_x, mapfac_ux, mf_v_xface, mf_scale_y, mf_u_yface, mapfac_vy,
                              horiz_transport_kind, vert_transport_kind,
                              horiz_upwind_frac, vert_upwind_frac,
                              z_face_lo, z_face_hi);

    }

    const bool xlo_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].lo(0) == AtmSimBCType::open);
    const bool xhi_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].hi(0) == AtmSimBCType::open);
    const bool ylo_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].lo(1) == AtmSimBCType::open);
    const bool yhi_is_open = (bc_host_ptr[BoundaryFieldIds::state_bc].hi(1) == AtmSimBCType::open);

    const Box& tbx = bxx;
    const Box& tby = bxy;
    const Box& tbz = bxz;

    const int domhi_z = domain.bigEnd(2);

    if (xlo_is_open)
    {
        Box xmom_slab_xlo, ymom_slab_xlo;
        if (tbx.smallEnd(0) == domain.smallEnd(0)) { xmom_slab_xlo = makeSlab(tbx,0,domain.smallEnd(0));}
        if (tby.smallEnd(0) == domain.smallEnd(0)) { ymom_slab_xlo = makeSlab(tby,0,domain.smallEnd(0));}

        ymom_slab_xlo = ClipOpenBCCorner(ymom_slab_xlo, 1, domain, ylo_is_open, yhi_is_open);

        bool is_lo_edge = true;

        TransportTendencyForOpenBC_Normal(x_momentum_tendency, xmom_slab_xlo, 0, u, cell_values, mf_scale_x, reciprocalSpacing, is_lo_edge);
        TransportTendencyForOpenBC_Tangent_YMomentum(y_momentum_tendency, ymom_slab_xlo, 0, v,
                                           x_momentum_arr, y_momentum_arr, omega,
                                           ay, az, detJ, mf_v_xface, mapfac_vy, mf_u_yface, reciprocalSpacing,
                                           is_lo_edge);
    }
    if (xhi_is_open)
    {
        Box xmom_slab_xhi, ymom_slab_xhi;
        if (tbx.bigEnd(0) == domain.bigEnd(0)+1)   { xmom_slab_xhi = makeSlab(tbx,0,domain.bigEnd(0)+1);}
        if (tby.bigEnd(0) == domain.bigEnd(0))     { ymom_slab_xhi = makeSlab(tby,0,domain.bigEnd(0)  );}

        ymom_slab_xhi = ClipOpenBCCorner(ymom_slab_xhi, 1, domain, ylo_is_open, yhi_is_open);

        TransportTendencyForOpenBC_Normal(x_momentum_tendency, xmom_slab_xhi, 0, u, cell_values, mf_scale_x, reciprocalSpacing);
        TransportTendencyForOpenBC_Tangent_YMomentum(y_momentum_tendency, ymom_slab_xhi, 0, v,
                                           x_momentum_arr, y_momentum_arr, omega,
                                           ay, az, detJ, mf_v_xface, mapfac_vy, mf_u_yface, reciprocalSpacing);
    }
    if (ylo_is_open)
    {
        Box xmom_slab_ylo, ymom_slab_ylo;
        if (tbx.smallEnd(1) == domain.smallEnd(1)) { xmom_slab_ylo = makeSlab(tbx,1,domain.smallEnd(1));}
        if (tby.smallEnd(1) == domain.smallEnd(1)) { ymom_slab_ylo = makeSlab(tby,1,domain.smallEnd(1));}

        xmom_slab_ylo = ClipOpenBCCorner(xmom_slab_ylo, 0, domain, xlo_is_open, xhi_is_open);

        bool is_lo_edge = true;
        TransportTendencyForOpenBC_Tangent_XMomentum(x_momentum_tendency, xmom_slab_ylo, 1, u,
                                           x_momentum_arr, y_momentum_arr, omega,
                                           ax, az, detJ, mapfac_ux, mf_u_yface, mf_v_xface, reciprocalSpacing,
                                           is_lo_edge);
        TransportTendencyForOpenBC_Normal(y_momentum_tendency, ymom_slab_ylo, 1, v, cell_values, mf_scale_y, reciprocalSpacing, is_lo_edge);
    }
    if (yhi_is_open)
    {
        Box xmom_slab_yhi, ymom_slab_yhi;
        if (tbx.bigEnd(1) == domain.bigEnd(1))     { xmom_slab_yhi = makeSlab(tbx,1,domain.bigEnd(1)  );}
        if (tby.bigEnd(1) == domain.bigEnd(1)+1)   { ymom_slab_yhi = makeSlab(tby,1,domain.bigEnd(1)+1);}

        xmom_slab_yhi = ClipOpenBCCorner(xmom_slab_yhi, 0, domain, xlo_is_open, xhi_is_open);

        TransportTendencyForOpenBC_Tangent_XMomentum(x_momentum_tendency, xmom_slab_yhi, 1, u,
                                           x_momentum_arr, y_momentum_arr, omega,
                                           ax, az, detJ, mapfac_ux, mf_u_yface, mf_v_xface, reciprocalSpacing);
        TransportTendencyForOpenBC_Normal(y_momentum_tendency, ymom_slab_yhi, 1, v, cell_values, mf_scale_y, reciprocalSpacing);
    }

    for (const OpenBCSegment& patch : OpenBCTangentSegments(tbz, domain,
                                                         xlo_is_open, xhi_is_open, ylo_is_open, yhi_is_open))
    {
        TransportTendencyForOpenBC_Tangent_ZMomentum(z_momentum_tendency, patch.box, patch.x_edge, patch.y_edge, w,
                                           x_momentum_arr, y_momentum_arr, omega,
                                           ax, ay, az, detJ, mf_scale_x, mf_scale_y, mf_u_yface, mf_v_xface, reciprocalSpacing,
                                           domhi_z);
    }
}

void
TransportTendencyForMom_ConstantDz (const Box& bxx, const Box& bxy, const Box& bxz,
                               const Array4<      Real>& x_momentum_tendency,
                               const Array4<      Real>& y_momentum_tendency,
                               const Array4<      Real>& z_momentum_tendency,
                               const Array4<const Real>& u,
                               const Array4<const Real>& v,
                               const Array4<const Real>& w,
                               const Array4<const Real>& x_momentum_arr,
                               const Array4<const Real>& y_momentum_arr,
                               const Array4<const Real>& omega,
                               const GpuArray<Real, AMREX_SPACEDIM>& reciprocalSpacing,
                               const amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                               const Array4<const Real>& mf_scale_x,
                               const Array4<const Real>& mapfac_ux,
                               const Array4<const Real>& mf_v_xface,
                               const Array4<const Real>& mf_scale_y,
                               const Array4<const Real>& mf_u_yface,
                               const Array4<const Real>& mapfac_vy,
                               const AdvectionMethod horiz_transport_kind,
                               const AdvectionMethod vert_transport_kind,
                               const Real horiz_upwind_frac,
                               const Real vert_upwind_frac,
                               TerrainKind& terrain_mode,
                               const int z_face_lo, const int z_face_hi)
{
    BL_PROFILE_VAR("TransportTendencyForMom_ConstantDz", TransportTendencyForMom_ConstantDz);

    AMREX_ALWAYS_ASSERT(bxz.smallEnd(2) > 0 || z_face_lo < 0);

    auto dxInv = reciprocalSpacing[0], invSpacingY = reciprocalSpacing[1], invSpacingZ = reciprocalSpacing[2];

    const bool on_fitted_terrain = ( terrain_mode == TerrainKind::StaticConforming ||
                                             terrain_mode == TerrainKind::DeformingMesh);

    AMREX_ALWAYS_ASSERT(!on_fitted_terrain && (terrain_mode != TerrainKind::EB));

    Box plane_box_u(bxx);   plane_box_u.setRange(2,0);   plane_box_u.grow({3,3,0});
    Box plane_box_v(bxy);   plane_box_v.setRange(2,0);   plane_box_v.grow({3,3,0});

    FArrayBox inv_map_scale_ux_fab(plane_box_u,1,The_Async_Arena());
    FArrayBox inv_map_scale_uy_fab(plane_box_u,1,The_Async_Arena());
    const Array4<Real>& inv_map_scale_ux = inv_map_scale_ux_fab.array();
    const Array4<Real>& inv_map_scale_uy = inv_map_scale_uy_fab.array();

    FArrayBox inv_map_scale_vx_fab(plane_box_v,1,The_Async_Arena());
    FArrayBox inv_map_scale_vy_fab(plane_box_v,1,The_Async_Arena());
    const Array4<Real>& inv_map_scale_vx = inv_map_scale_vx_fab.array();
    const Array4<Real>& inv_map_scale_vy = inv_map_scale_vy_fab.array();

    ParallelFor(plane_box_u, plane_box_v,
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_ux(i,j,0) = one / mapfac_ux(i,j,0);
        inv_map_scale_uy(i,j,0) = one / mf_u_yface(i,j,0);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_vx(i,j,0) = one / mf_v_xface(i,j,0);
        inv_map_scale_vy(i,j,0) = one / mapfac_vy(i,j,0);
    });

    if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd && vert_transport_kind == AdvectionMethod::Symmetric_2nd)
    {
            ParallelFor(bxx, bxy, bxz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real xface_flux_hi = fourth * (x_momentum_arr(i, j  , k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i+1, j  , k) * inv_map_scale_uy(i+1,j,0)) * (u(i+1,j,k) + u(i,j,k));
                Real xface_flux_lo = fourth * (x_momentum_arr(i, j  , k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i-1, j  , k) * inv_map_scale_uy(i-1,j,0)) * (u(i-1,j,k) + u(i,j,k));

                Real yface_flux_hi = fourth * (y_momentum_arr(i, j+1, k) * inv_map_scale_vx(i,j+1,0) + y_momentum_arr(i-1, j+1, k) * inv_map_scale_vx(i-1,j+1,0)) * (u(i,j+1,k) + u(i,j,k));
                Real yface_flux_lo = fourth * (y_momentum_arr(i, j  , k) * inv_map_scale_vx(i,j  ,0) + y_momentum_arr(i-1, j  , k) * inv_map_scale_vx(i-1,j  ,0)) * (u(i,j-1,k) + u(i,j,k));

                Real zface_flux_hi = fourth * (omega(i, j, k+1) + omega(i-1, j, k+1)) * (u(i,j,k+1) + u(i,j,k));
                Real zface_flux_lo = fourth * (omega(i, j, k  ) + omega(i-1, j, k  )) * (u(i,j,k-1) + u(i,j,k));

                Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                x_momentum_tendency(i, j, k) = -convectiveTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
                Real xface_flux_hi = fourth * (x_momentum_arr(i+1, j, k) * inv_map_scale_uy(i+1,j,0) + x_momentum_arr(i+1, j-1, k) * inv_map_scale_uy(i+1,j-1,0)) * (v(i+1,j,k) + v(i,j,k));
                Real xface_flux_lo = fourth * (x_momentum_arr(i  , j, k) * inv_map_scale_uy(i  ,j,0) + x_momentum_arr(i  , j-1, k) * inv_map_scale_uy(i  ,j-1,0)) * (v(i-1,j,k) + v(i,j,k));

                Real yface_flux_hi = fourth * (y_momentum_arr(i  ,j+1,k) * inv_map_scale_vx(i,j+1,0) + y_momentum_arr(i  ,j  ,k) * inv_map_scale_vx(i,j  ,0)) * (v(i,j+1,k) + v(i,j,k));
                Real yface_flux_lo = fourth * (y_momentum_arr(i  ,j  ,k) * inv_map_scale_vx(i,j  ,0) + y_momentum_arr(i  ,j-1,k) * inv_map_scale_vx(i,j-1,0)) * (v(i,j-1,k) + v(i,j,k));

                Real zface_flux_hi = fourth * (omega(i, j, k+1) + omega(i, j-1, k+1)) * (v(i,j,k+1) + v(i,j,k));
                Real zface_flux_lo = fourth * (omega(i, j, k  ) + omega(i, j-1, k  )) * (v(i,j,k-1) + v(i,j,k));

                Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                y_momentum_tendency(i, j, k) = -convectiveTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
                Real xface_flux_hi = fourth*(x_momentum_arr(i+1,j  ,k) + x_momentum_arr(i+1, j, k-1)) * inv_map_scale_uy(i+1,j  ,0) * (w(i+1,j,k) + w(i,j,k));
                Real xface_flux_lo = fourth*(x_momentum_arr(i  ,j  ,k) + x_momentum_arr(i  , j, k-1)) * inv_map_scale_uy(i  ,j  ,0) * (w(i-1,j,k) + w(i,j,k));

                Real yface_flux_hi = fourth*(y_momentum_arr(i  ,j+1,k) + y_momentum_arr(i, j+1, k-1)) * inv_map_scale_vx(i  ,j+1,0) * (w(i,j+1,k) + w(i,j,k));
                Real yface_flux_lo = fourth*(y_momentum_arr(i  ,j  ,k) + y_momentum_arr(i, j  , k-1)) * inv_map_scale_vx(i  ,j  ,0) * (w(i,j-1,k) + w(i,j,k));

                Real zface_flux_lo = fourth * (omega(i,j,k) + omega(i,j,k-1)) * (w(i,j,k) + w(i,j,k-1));

                Real zface_flux_hi = (k == z_face_hi) ? omega(i,j,k) * w(i,j,k) :
                    fourth * (omega(i,j,k) + omega(i,j,k+1)) * (w(i,j,k) + w(i,j,k+1));

                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                z_momentum_tendency(i, j, k) = -convectiveTendency;
            });

    } else {
        dispatch_vertical_flux_divergence(horiz_transport_kind, bxx, bxy, bxz,
                                          x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                          x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                          reciprocalSpacing, stretch_dz_dev,
                                          mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                          mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                          horiz_upwind_frac, vert_upwind_frac,
                                          vert_transport_kind, z_face_lo, z_face_hi);
    }
}

void
TransportTendencyForMom_GradedDz (const Box& bxx, const Box& bxy, const Box& bxz,
                                const Array4<      Real>& x_momentum_tendency,
                                const Array4<      Real>& y_momentum_tendency,
                                const Array4<      Real>& z_momentum_tendency,
                                const Array4<const Real>& u,
                                const Array4<const Real>& v,
                                const Array4<const Real>& w,
                                const Array4<const Real>& x_momentum_arr,
                                const Array4<const Real>& y_momentum_arr,
                                const Array4<const Real>& omega,
                                const GpuArray<Real,AMREX_SPACEDIM>& reciprocalSpacing,
                                const Gpu::DeviceVector<Real>& stretch_dz_dev,
                                const Array4<const Real>& mf_scale_x,
                                const Array4<const Real>& mapfac_ux,
                                const Array4<const Real>& mf_v_xface,
                                const Array4<const Real>& mf_scale_y,
                                const Array4<const Real>& mf_u_yface,
                                const Array4<const Real>& mapfac_vy,
                                const AdvectionMethod horiz_transport_kind,
                                const AdvectionMethod vert_transport_kind,
                                const Real horiz_upwind_frac,
                                const Real vert_upwind_frac,
                                const int z_face_lo, const int z_face_hi)
{
    BL_PROFILE_VAR("TransportTendencyForMom_GradedDz", TransportTendencyForMom_GradedDz);

    AMREX_ALWAYS_ASSERT(bxz.smallEnd(2) > 0 || z_face_lo < 0);

    auto dxInv = reciprocalSpacing[0]; auto invSpacingY = reciprocalSpacing[1];

    Box plane_box_u(bxx);   plane_box_u.setRange(2,0);   plane_box_u.grow({3,3,0});
    Box plane_box_v(bxy);   plane_box_v.setRange(2,0);   plane_box_v.grow({3,3,0});

    FArrayBox inv_map_scale_ux_fab(plane_box_u,1,The_Async_Arena());
    FArrayBox inv_map_scale_uy_fab(plane_box_u,1,The_Async_Arena());
    const Array4<Real>& inv_map_scale_ux = inv_map_scale_ux_fab.array();
    const Array4<Real>& inv_map_scale_uy = inv_map_scale_uy_fab.array();

    FArrayBox inv_map_scale_vx_fab(plane_box_v,1,The_Async_Arena());
    FArrayBox inv_map_scale_vy_fab(plane_box_v,1,The_Async_Arena());
    const Array4<Real>& inv_map_scale_vx = inv_map_scale_vx_fab.array();
    const Array4<Real>& inv_map_scale_vy = inv_map_scale_vy_fab.array();

    ParallelFor(plane_box_u, plane_box_v,
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_ux(i,j,0) = one / mapfac_ux(i,j,0);
        inv_map_scale_uy(i,j,0) = one / mf_u_yface(i,j,0);
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
    {
        inv_map_scale_vx(i,j,0) = one / mf_v_xface(i,j,0);
        inv_map_scale_vy(i,j,0) = one / mapfac_vy(i,j,0);
    });

    auto z_spacing_ptr = stretch_dz_dev.data();

    if (horiz_transport_kind == AdvectionMethod::Symmetric_2nd && vert_transport_kind == AdvectionMethod::Symmetric_2nd)
    {
            const int num_z_spacing = static_cast<int>(stretch_dz_dev.size());
            ParallelFor(bxx, bxy, bxz,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                Real xface_flux_hi = fourth * (x_momentum_arr(i, j  , k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i+1, j  , k) * inv_map_scale_uy(i+1,j,0)) * (u(i+1,j,k) + u(i,j,k));
                Real xface_flux_lo = fourth * (x_momentum_arr(i, j  , k) * inv_map_scale_uy(i,j,0) + x_momentum_arr(i-1, j  , k) * inv_map_scale_uy(i-1,j,0)) * (u(i-1,j,k) + u(i,j,k));

                Real yface_flux_hi = fourth * (y_momentum_arr(i, j+1, k) * inv_map_scale_vx(i,j+1,0) + y_momentum_arr(i-1, j+1, k) * inv_map_scale_vx(i-1,j+1,0)) * (u(i,j+1,k) + u(i,j,k));
                Real yface_flux_lo = fourth * (y_momentum_arr(i, j  , k) * inv_map_scale_vx(i,j  ,0) + y_momentum_arr(i-1, j  , k) * inv_map_scale_vx(i-1,j  ,0)) * (u(i,j-1,k) + u(i,j,k));

                Real zface_flux_hi = fourth * (omega(i, j, k+1) + omega(i-1, j, k+1)) * (u(i,j,k+1) + u(i,j,k));
                Real zface_flux_lo = fourth * (omega(i, j, k  ) + omega(i-1, j, k  )) * (u(i,j,k-1) + u(i,j,k));

                Real map_area_factor = mapfac_ux(i,j,0) * mf_u_yface(i,j,0);

                Real invSpacingZ = one/z_spacing_ptr[k];

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                x_momentum_tendency(i, j, k) = -convectiveTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
                Real xface_flux_hi = fourth * (x_momentum_arr(i+1, j, k) * inv_map_scale_uy(i+1,j,0) + x_momentum_arr(i+1, j-1, k) * inv_map_scale_uy(i+1,j-1,0)) * (v(i+1,j,k) + v(i,j,k));
                Real xface_flux_lo = fourth * (x_momentum_arr(i  , j, k) * inv_map_scale_uy(i  ,j,0) + x_momentum_arr(i  , j-1, k) * inv_map_scale_uy(i  ,j-1,0)) * (v(i-1,j,k) + v(i,j,k));

                Real yface_flux_hi = fourth * (y_momentum_arr(i  ,j+1,k) * inv_map_scale_vx(i,j+1,0) + y_momentum_arr(i  ,j  ,k) * inv_map_scale_vx(i,j  ,0)) * (v(i,j+1,k) + v(i,j,k));
                Real yface_flux_lo = fourth * (y_momentum_arr(i  ,j  ,k) * inv_map_scale_vx(i,j  ,0) + y_momentum_arr(i  ,j-1,k) * inv_map_scale_vx(i,j-1,0)) * (v(i,j-1,k) + v(i,j,k));

                Real zface_flux_hi = fourth * (omega(i, j, k+1) + omega(i, j-1, k+1)) * (v(i,j,k+1) + v(i,j,k));
                Real zface_flux_lo = fourth * (omega(i, j, k  ) + omega(i, j-1, k  )) * (v(i,j,k-1) + v(i,j,k));

                Real map_area_factor = mf_v_xface(i,j,0) * mapfac_vy(i,j,0);

                Real invSpacingZ = one/z_spacing_ptr[k];

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                y_momentum_tendency(i, j, k) = -convectiveTendency;
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
                Real xface_flux_hi = fourth*(x_momentum_arr(i+1,j  ,k) + x_momentum_arr(i+1, j, k-1)) * inv_map_scale_uy(i+1,j  ,0) * (w(i+1,j,k) + w(i,j,k));
                Real xface_flux_lo = fourth*(x_momentum_arr(i  ,j  ,k) + x_momentum_arr(i  , j, k-1)) * inv_map_scale_uy(i  ,j  ,0) * (w(i-1,j,k) + w(i,j,k));

                Real yface_flux_hi = fourth*(y_momentum_arr(i  ,j+1,k) + y_momentum_arr(i, j+1, k-1)) * inv_map_scale_vx(i  ,j+1,0) * (w(i,j+1,k) + w(i,j,k));
                Real yface_flux_lo = fourth*(y_momentum_arr(i  ,j  ,k) + y_momentum_arr(i, j  , k-1)) * inv_map_scale_vx(i  ,j  ,0) * (w(i,j-1,k) + w(i,j,k));

                Real zface_flux_lo = fourth * (omega(i,j,k) + omega(i,j,k-1)) * (w(i,j,k) + w(i,j,k-1));

                Real zface_flux_hi = (k == z_face_hi) ? omega(i,j,k) * w(i,j,k) :
                    fourth * (omega(i,j,k) + omega(i,j,k+1)) * (w(i,j,k) + w(i,j,k+1));

                Real map_area_factor = mf_scale_x(i,j,0) * mf_scale_y(i,j,0);

                Real invSpacingZ = (k <= 0)    ? ((z_face_lo < 0) ? two / (z_spacing_ptr[0] + z_spacing_ptr[num_z_spacing-1]) : one / z_spacing_ptr[0]) :
                             (k >= num_z_spacing) ? ((z_face_lo < 0) ? two / (z_spacing_ptr[0] + z_spacing_ptr[num_z_spacing-1]) : one / z_spacing_ptr[num_z_spacing-1]) :
                                           two / (z_spacing_ptr[k] + z_spacing_ptr[k-1]);

                Real convectiveTendency = (xface_flux_hi - xface_flux_lo) * dxInv * map_area_factor
                                  + (yface_flux_hi - yface_flux_lo) * invSpacingY * map_area_factor
                                  + (zface_flux_hi - zface_flux_lo) * invSpacingZ;
                z_momentum_tendency(i, j, k) = -convectiveTendency;
            });

    } else {
        dispatch_vertical_flux_divergence(horiz_transport_kind, bxx, bxy, bxz,
                                          x_momentum_tendency, y_momentum_tendency, z_momentum_tendency,
                                          x_momentum_arr, y_momentum_arr, omega, u, v, w,
                                          reciprocalSpacing, stretch_dz_dev,
                                          mf_scale_x, inv_map_scale_ux, inv_map_scale_vx,
                                          mf_scale_y, inv_map_scale_uy, inv_map_scale_vy,
                                          horiz_upwind_frac, vert_upwind_frac,
                                          vert_transport_kind, z_face_lo, z_face_hi);
    }
}
