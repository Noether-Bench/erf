#ifndef ATMSIM_TRANSPORT_H_
#define ATMSIM_TRANSPORT_H_

#include "AMReX.H"
#include "AMReX_MultiFab.H"
#include "AMReX_iMultiFab.H"
#include "AMReX_BCRec.H"
#include "AMReX_YAFluxRegister.H"

#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_SurfaceFluxLayer.H"
#include "ATMSIM_EMBBOUND.H"

enum class DensityTransport { Advected, Held };

void TransportTendencyForRho (const amrex::Box& bx,
                         const amrex::Array4<amrex::Real>& src,
                         const amrex::Array4<const amrex::Real>& x_momentum_arr,
                         const amrex::Array4<const amrex::Real>& y_momentum_arr,
                         const amrex::Array4<const amrex::Real>& omega,
                         const amrex::Array4<      amrex::Real>& mean_xmom,
                         const amrex::Array4<      amrex::Real>& mean_ymom,
                         const amrex::Array4<      amrex::Real>& mean_zmom,
                         const amrex::Array4<const amrex::Real>& x_metric_arr,
                         const amrex::Array4<const amrex::Real>& y_metric_arr,
                         const amrex::Array4<const amrex::Real>& z_metric_arr,
                         const amrex::Array4<const amrex::Real>& detJ,
                         const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                         const amrex::Array4<const amrex::Real>& mf_scale_x,
                         const amrex::Array4<const amrex::Real>& mf_scale_y,
                         const amrex::Array4<const amrex::Real>& mf_u_yface,
                         const amrex::Array4<const amrex::Real>& mf_v_xface,
                         const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
                         DensityTransport density_transport);

void TransportTendencyForScalars (const amrex::Box& bx,
                             const int icomp, const int ncomp,
                             const amrex::Array4<const amrex::Real>& mean_xmom,
                             const amrex::Array4<const amrex::Real>& mean_ymom,
                             const amrex::Array4<const amrex::Real>& mean_zmom,
                             const amrex::Array4<const amrex::Real>& upwind_x,
                             const amrex::Array4<const amrex::Real>& upwind_y,
                             const amrex::Array4<const amrex::Real>& upwind_z,
                             const amrex::Array4<const amrex::Real>& cell_primitives,
                             const amrex::Array4<amrex::Real>& src,
                             const amrex::Array4<const amrex::Real>& vf_arr,
                             const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                             const amrex::Array4<const amrex::Real>& mf_scale_x,
                             const amrex::Array4<const amrex::Real>& mf_scale_y,
                             const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                             const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                             const amrex::GpuArray<const amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& face_flux_arr,
                             const amrex::Box& domain,
                             const amrex::BCRec* bc_host_ptr);

void TransportTendencyForMom (const amrex::MFIter& mfi,
                         const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                         const amrex::Vector<amrex::Box>& x_face_grown_boxes,
                         const amrex::Vector<amrex::Box>& y_face_grown_boxes,
                         const amrex::Vector<amrex::Box>& z_face_grown_boxes,
                         const amrex::Array4<      amrex::Real>& x_momentum_tendency, const amrex::Array4<      amrex::Real>& y_momentum_tendency,
                         const amrex::Array4<      amrex::Real>& z_momentum_tendency,
                         const amrex::Array4<const amrex::Real>& rho,
                         const amrex::Array4<const amrex::Real>& u        , const amrex::Array4<const amrex::Real>& v,
                         const amrex::Array4<const amrex::Real>& w        ,
                         const amrex::Array4<const amrex::Real>& x_momentum_arr    , const amrex::Array4<const amrex::Real>& y_momentum_arr,
                         const amrex::Array4<const amrex::Real>& Omega    ,
                         const amrex::Array4<const amrex::Real>& z_node_heights,
                         const amrex::Array4<const amrex::Real>& ax,
                         const amrex::Array4<const amrex::Real>& ay,
                         const amrex::Array4<const amrex::Real>& az,
                         const amrex::Array4<const amrex::Real>& detJ,
                               amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                         const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                         const amrex::Array4<const amrex::Real>& mf_scale_x,
                         const amrex::Array4<const amrex::Real>& mapfac_ux,
                         const amrex::Array4<const amrex::Real>& mf_v_xface,
                         const amrex::Array4<const amrex::Real>& mf_scale_y,
                         const amrex::Array4<const amrex::Real>& mf_u_yface,
                         const amrex::Array4<const amrex::Real>& mapfac_vy,
                         const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                         const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                         MeshType& grid_kind, TerrainKind& terrain_mode,
                         const eb_& ebfact,
                               amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& u_face_flux_arr,
                               amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& v_face_flux_arr,
                               amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& w_face_flux_arr,
                         const amrex::Vector<amrex::iMultiFab>& phys_boundary_mask,
                         const bool already_on_centroids,
                         const int z_face_lo, const int z_face_hi,
                         const amrex::Box& domain,
                         const amrex::BCRec* bc_host_ptr);

void TransportTendencyForMom_ConstantDz (
                            const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                            const amrex::Array4<      amrex::Real>& x_momentum_tendency, const amrex::Array4<      amrex::Real>& y_momentum_tendency,
                            const amrex::Array4<      amrex::Real>& z_momentum_tendency,
                            const amrex::Array4<const amrex::Real>& u        , const amrex::Array4<const amrex::Real>& v,
                            const amrex::Array4<const amrex::Real>& w        ,
                            const amrex::Array4<const amrex::Real>& x_momentum_arr    , const amrex::Array4<const amrex::Real>& y_momentum_arr,
                            const amrex::Array4<const amrex::Real>& Omega    ,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                            const amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                            const amrex::Array4<const amrex::Real>& mf_scale_x,
                            const amrex::Array4<const amrex::Real>& mapfac_ux,
                            const amrex::Array4<const amrex::Real>& mf_v_xface,
                            const amrex::Array4<const amrex::Real>& mf_scale_y,
                            const amrex::Array4<const amrex::Real>& mf_u_yface,
                            const amrex::Array4<const amrex::Real>& mapfac_vy,
                            const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                            const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                            TerrainKind& terrain_mode,
                            const int z_face_lo, const int z_face_hi);

void TransportTendencyForMom_GradedDz (
                            const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                            const amrex::Array4<      amrex::Real>& x_momentum_tendency, const amrex::Array4<      amrex::Real>& y_momentum_tendency,
                            const amrex::Array4<      amrex::Real>& z_momentum_tendency,
                            const amrex::Array4<const amrex::Real>& u        , const amrex::Array4<const amrex::Real>& v,
                            const amrex::Array4<const amrex::Real>& w        ,
                            const amrex::Array4<const amrex::Real>& x_momentum_arr    , const amrex::Array4<const amrex::Real>& y_momentum_arr,
                            const amrex::Array4<const amrex::Real>& Omega    ,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                            const amrex::Gpu::DeviceVector<amrex::Real>& stretch_dz_dev,
                            const amrex::Array4<const amrex::Real>& mf_scale_x,
                            const amrex::Array4<const amrex::Real>& mapfac_ux,
                            const amrex::Array4<const amrex::Real>& mf_v_xface,
                            const amrex::Array4<const amrex::Real>& mf_scale_y,
                            const amrex::Array4<const amrex::Real>& mf_u_yface,
                            const amrex::Array4<const amrex::Real>& mapfac_vy,
                            const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                            const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                            const int z_face_lo, const int z_face_hi);

void TransportTendencyForMom_Curvilinear (
                            const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                            const amrex::Array4<      amrex::Real>& x_momentum_tendency, const amrex::Array4<      amrex::Real>& y_momentum_tendency,
                            const amrex::Array4<      amrex::Real>& z_momentum_tendency,
                            const amrex::Array4<const amrex::Real>& u        , const amrex::Array4<const amrex::Real>& v,
                            const amrex::Array4<const amrex::Real>& w        ,
                            const amrex::Array4<const amrex::Real>& x_momentum_arr    , const amrex::Array4<const amrex::Real>& y_momentum_arr,
                            const amrex::Array4<const amrex::Real>& Omega    ,
                            const amrex::Array4<const amrex::Real>& z_node_heights,
                            const amrex::Array4<const amrex::Real>& ax,
                            const amrex::Array4<const amrex::Real>& ay,
                            const amrex::Array4<const amrex::Real>& az,
                            const amrex::Array4<const amrex::Real>& detJ,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                            const amrex::Array4<const amrex::Real>& mf_scale_x,
                            const amrex::Array4<const amrex::Real>& mapfac_ux,
                            const amrex::Array4<const amrex::Real>& mf_v_xface,
                            const amrex::Array4<const amrex::Real>& mf_scale_y,
                            const amrex::Array4<const amrex::Real>& mf_u_yface,
                            const amrex::Array4<const amrex::Real>& mapfac_vy,
                            const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                            const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                            const int z_face_lo, const int z_face_hi);

void TransportTendencyForMom_Embedded (const amrex::MFIter& mfi,
                            const amrex::Box& bxx, const amrex::Box& bxy, const amrex::Box& bxz,
                            const amrex::Vector<amrex::Box>& x_face_grown_boxes,
                            const amrex::Vector<amrex::Box>& y_face_grown_boxes,
                            const amrex::Vector<amrex::Box>& z_face_grown_boxes,
                            const amrex::Array4<      amrex::Real>& x_momentum_tendency, const amrex::Array4<      amrex::Real>& y_momentum_tendency,
                            const amrex::Array4<      amrex::Real>& z_momentum_tendency,
                            const amrex::Array4<const amrex::Real>& u        , const amrex::Array4<const amrex::Real>& v,
                            const amrex::Array4<const amrex::Real>& w        ,
                            const amrex::Array4<const amrex::Real>& x_momentum_arr    , const amrex::Array4<const amrex::Real>& y_momentum_arr,
                            const amrex::Array4<const amrex::Real>& Omega    ,
                            const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                            const amrex::Array4<const amrex::Real>& mf_scale_x,
                            const amrex::Array4<const amrex::Real>& mapfac_ux,
                            const amrex::Array4<const amrex::Real>& mf_v_xface,
                            const amrex::Array4<const amrex::Real>& mf_scale_y,
                            const amrex::Array4<const amrex::Real>& mf_u_yface,
                            const amrex::Array4<const amrex::Real>& mapfac_vy,
                            const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                            const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                            const eb_& ebfact,
                                  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& u_face_flux_arr,
                                  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& v_face_flux_arr,
                                  amrex::GpuArray<amrex::Array4<amrex::Real>, AMREX_SPACEDIM>& w_face_flux_arr,
                            const amrex::Vector<amrex::iMultiFab>& phys_boundary_mask,
                            const bool already_on_centroids,
                            const int z_face_lo, const int z_face_hi,
                            const amrex::Box& domain);

inline amrex::Box
ShrinkZMomentumRegionAtDomainEnds (amrex::Box b, const amrex::Box& domain)
{
    if (b.smallEnd(2) == domain.smallEnd(2))   { b.growLo(2,-1); }
    if (b.bigEnd(2)   == domain.bigEnd(2) + 1) { b.growHi(2,-1); }
    return b;
}

enum struct OpenEdge : int { lo = -1, none = 0, hi = 1 };

struct OpenBCSegment {
    amrex::Box  box;
    OpenEdge x_edge = OpenEdge::none;
    OpenEdge y_edge = OpenEdge::none;
};

inline amrex::Box
ClipOpenBCCorner (amrex::Box b,
                  const int dim,
                  const amrex::Box& domain,
                  const bool lo_is_open,
                  const bool hi_is_open)
{
    if (!b.ok()) { return b; }

    const int dom_lo = domain.smallEnd(dim);
    const int dom_hi = domain.bigEnd(dim) + (b.ixType().nodeCentered(dim) ? 1 : 0);

    if (lo_is_open && b.smallEnd(dim) == dom_lo) { b.growLo(dim,-1); }
    if (hi_is_open && b.bigEnd(dim)   == dom_hi) { b.growHi(dim,-1); }

    return b;
}

inline amrex::Box
OpenBCCornerRegion (amrex::Box b,
                 const amrex::Box& domain,
                 const OpenEdge x_edge,
                 const OpenEdge y_edge)
{
    AMREX_ALWAYS_ASSERT(x_edge != OpenEdge::none && y_edge != OpenEdge::none);

    if (!b.ok()) { return amrex::Box(); }

    const OpenEdge side[2] = {x_edge, y_edge};
    for (int dim(0); dim < 2; ++dim) {
        const int idx = (side[dim] == OpenEdge::lo) ?
                         domain.smallEnd(dim) :
                         domain.bigEnd(dim) + (b.ixType().nodeCentered(dim) ? 1 : 0);
        if (idx < b.smallEnd(dim) || idx > b.bigEnd(dim)) { return amrex::Box(); }
        b = amrex::makeSlab(b, dim, idx);
    }

    return b;
}

inline amrex::Vector<OpenBCSegment>
OpenBCTangentSegments (const amrex::Box& b,
                      const amrex::Box& domain,
                      const bool xlo_is_open,
                      const bool xhi_is_open,
                      const bool ylo_is_open,
                      const bool yhi_is_open)
{
    amrex::Vector<OpenBCSegment> patches;
    if (!b.ok()) { return patches; }
    patches.reserve(8);

    const int domain_x_hi = domain.bigEnd(0) + (b.ixType().nodeCentered(0) ? 1 : 0);
    const int domain_y_hi = domain.bigEnd(1) + (b.ixType().nodeCentered(1) ? 1 : 0);

    if (xlo_is_open && b.smallEnd(0) == domain.smallEnd(0)) {
        amrex::Box e = ClipOpenBCCorner(amrex::makeSlab(b,0,domain.smallEnd(0)), 1, domain, ylo_is_open, yhi_is_open);
        if (e.ok()) { patches.push_back({e, OpenEdge::lo, OpenEdge::none}); }
    }
    if (xhi_is_open && b.bigEnd(0) == domain_x_hi) {
        amrex::Box e = ClipOpenBCCorner(amrex::makeSlab(b,0,domain_x_hi), 1, domain, ylo_is_open, yhi_is_open);
        if (e.ok()) { patches.push_back({e, OpenEdge::hi, OpenEdge::none}); }
    }
    if (ylo_is_open && b.smallEnd(1) == domain.smallEnd(1)) {
        amrex::Box e = ClipOpenBCCorner(amrex::makeSlab(b,1,domain.smallEnd(1)), 0, domain, xlo_is_open, xhi_is_open);
        if (e.ok()) { patches.push_back({e, OpenEdge::none, OpenEdge::lo}); }
    }
    if (yhi_is_open && b.bigEnd(1) == domain_y_hi) {
        amrex::Box e = ClipOpenBCCorner(amrex::makeSlab(b,1,domain_y_hi), 0, domain, xlo_is_open, xhi_is_open);
        if (e.ok()) { patches.push_back({e, OpenEdge::none, OpenEdge::hi}); }
    }

    for (OpenEdge x_edge : {OpenEdge::lo, OpenEdge::hi}) {
        if (!((x_edge == OpenEdge::lo) ? xlo_is_open : xhi_is_open)) { continue; }
        for (OpenEdge y_edge : {OpenEdge::lo, OpenEdge::hi}) {
            if (!((y_edge == OpenEdge::lo) ? ylo_is_open : yhi_is_open)) { continue; }
            amrex::Box c = OpenBCCornerRegion(b, domain, x_edge, y_edge);
            if (c.ok()) { patches.push_back({c, x_edge, y_edge}); }
        }
    }

    return patches;
}

void
TransportTendencyForOpenBC_Normal (const amrex::Array4<      amrex::Real>& rhs_arr,
                              const amrex::Box& bx,
                              const int& dir,
                              const amrex::Array4<const amrex::Real>& velocity_norm_arr,
                              const amrex::Array4<const amrex::Real>& cell_values_arr,
                              const amrex::Array4<const amrex::Real>& mapfac_norm,
                              const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dxInv,
                              const bool is_lo_edge=false);

void
TransportTendencyForOpenBC_Tangent_XMomentum (const amrex::Array4<      amrex::Real>& x_momentum_tendency,
                                    const amrex::Box& bxx,
                                    const int& dir,
                                    const amrex::Array4<const amrex::Real>& u,
                                    const amrex::Array4<const amrex::Real>& x_momentum_arr,
                                    const amrex::Array4<const amrex::Real>& y_momentum_arr,
                                    const amrex::Array4<const amrex::Real>& Omega,
                                    const amrex::Array4<const amrex::Real>& ax,
                                    const amrex::Array4<const amrex::Real>& az,
                                    const amrex::Array4<const amrex::Real>& detJ,
                                    const amrex::Array4<const amrex::Real>& mapfac_ux,
                                    const amrex::Array4<const amrex::Real>& mf_u_yface,
                                    const amrex::Array4<const amrex::Real>& mf_v_xface,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                    const bool is_lo_edge=false);

void
TransportTendencyForOpenBC_Tangent_YMomentum (const amrex::Array4<      amrex::Real>& y_momentum_tendency,
                                    const amrex::Box& bxy,
                                    const int& dir,
                                    const amrex::Array4<const amrex::Real>& v,
                                    const amrex::Array4<const amrex::Real>& x_momentum_arr,
                                    const amrex::Array4<const amrex::Real>& y_momentum_arr,
                                    const amrex::Array4<const amrex::Real>& Omega,
                                    const amrex::Array4<const amrex::Real>& ay,
                                    const amrex::Array4<const amrex::Real>& az,
                                    const amrex::Array4<const amrex::Real>& detJ,
                                    const amrex::Array4<const amrex::Real>& mf_v_xface,
                                    const amrex::Array4<const amrex::Real>& mapfac_vy,
                                    const amrex::Array4<const amrex::Real>& mf_u_yface,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                    const bool is_lo_edge=false);

void
TransportTendencyForOpenBC_Tangent_ZMomentum (const amrex::Array4<      amrex::Real>& z_momentum_tendency,
                                    const amrex::Box& bxz,
                                    const OpenEdge x_edge,
                                    const OpenEdge y_edge,
                                    const amrex::Array4<const amrex::Real>& w,
                                    const amrex::Array4<const amrex::Real>& x_momentum_arr,
                                    const amrex::Array4<const amrex::Real>& y_momentum_arr,
                                    const amrex::Array4<const amrex::Real>& Omega,
                                    const amrex::Array4<const amrex::Real>& ax,
                                    const amrex::Array4<const amrex::Real>& ay,
                                    const amrex::Array4<const amrex::Real>& az,
                                    const amrex::Array4<const amrex::Real>& detJ,
                                    const amrex::Array4<const amrex::Real>& mf_scale_x,
                                    const amrex::Array4<const amrex::Real>& mf_scale_y,
                                    const amrex::Array4<const amrex::Real>& mf_u_yface,
                                    const amrex::Array4<const amrex::Real>& mf_v_xface,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing,
                                    const int domhi_z);

void
TransportTendencyForOpenBC_Tangent_Scalars (const amrex::Box& bx,
                                       const OpenEdge x_edge,
                                       const OpenEdge y_edge,
                                       const int scalar_first_comp,
                                       const int tendency_first_comp,
                                       const int ncomp,
                                       const amrex::Array4<      amrex::Real>& rhs,
                                       const amrex::Array4<const amrex::Real>& scalar,
                                       const amrex::Array4<const amrex::Real>& mean_xmom,
                                       const amrex::Array4<const amrex::Real>& mean_ymom,
                                       const amrex::Array4<const amrex::Real>& mean_zmom,
                                       const amrex::Array4<const amrex::Real>& detJ,
                                       const amrex::Array4<const amrex::Real>& mf_scale_x,
                                       const amrex::Array4<const amrex::Real>& mf_scale_y,
                                       const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing);

void
TransportTendencyForOpenBC_Tangent_Conserved (const amrex::Box& bx,
                                    const OpenEdge x_edge,
                                    const OpenEdge y_edge,
                                    const int& icomp,
                                    const int& ncomp,
                                    const amrex::Array4<      amrex::Real>& cell_tendency,
                                    const amrex::Array4<const amrex::Real>& cell_primitives,
                                    const amrex::Array4<const amrex::Real>& mean_xmom,
                                    const amrex::Array4<const amrex::Real>& mean_ymom,
                                    const amrex::Array4<const amrex::Real>& mean_zmom,
                                    const amrex::Array4<const amrex::Real>& detJ,
                                    const amrex::Array4<const amrex::Real>& mf_scale_x,
                                    const amrex::Array4<const amrex::Real>& mf_scale_y,
                                    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& reciprocalSpacing);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
amrex::Real
TransportTendencyForOpenBC_Tangent (const int& i,
                               const int& j,
                               const int& k,
                               const int& nprim,
                               const int& dir,
                               const amrex::Array4<const amrex::Real>& primitive_tangent_arr,
                               const amrex::Array4<const amrex::Real>& momentum_norm_arr,
                               const amrex::Array4<const amrex::Real>& mapfac_norm,
                               const amrex::Real& dxInv,
                               const bool is_lo_edge,
                               const bool average_in_x,
                               const bool average_in_y,
                               const bool average_in_z);

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
AdvectionMethod
EfficientTransportScheme (int nrk, AdvectionMethod transport_kind)
{
    AdvectionMethod eff_transport_kind;

    if (nrk == 0) {

        eff_transport_kind = AdvectionMethod::Symmetric_2nd;

    } else if (nrk == 1) {

        if ( (transport_kind == AdvectionMethod::Symmetric_2nd) ||
             (transport_kind == AdvectionMethod::Upwind_Order3)   ||
             (transport_kind == AdvectionMethod::Central_Order4) ||
             (transport_kind == AdvectionMethod::Weno_Order3)       ||
             (transport_kind == AdvectionMethod::Weno_Order3Z)      ||
             (transport_kind == AdvectionMethod::Weno_Order3Mapped)    )
            {
                eff_transport_kind = AdvectionMethod::Symmetric_2nd;

            } else if ( (transport_kind == AdvectionMethod::Upwind_Quintic) ||
                        (transport_kind == AdvectionMethod::Nonosc_5)     ||
                        (transport_kind == AdvectionMethod::Nonosc_5Z)    )
            {
                eff_transport_kind = AdvectionMethod::Upwind_Order3;

            } else {

            eff_transport_kind = AdvectionMethod::Central_Order4;
        }

    } else {

        eff_transport_kind = transport_kind;
    }

    return(eff_transport_kind);
}
#endif
