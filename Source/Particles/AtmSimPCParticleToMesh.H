
#ifndef ATMSIMPC_PARTICLE_TO_MESH_H_
#define ATMSIMPC_PARTICLE_TO_MESH_H_

#include <ATMSIMPC.H>
#include <ATMSIM_TerrainCoordMap.H>
#include <AMReX_MultiFabUtil.H>

template<typename DepositValueFunctor>
void ATMSIMPC::AtmSimPCParticleToMesh (amrex::MultiFab& a_mf,
                                 const amrex::MultiFab& a_nodal_z_coords,
                                 int a_lev, int a_comp,
                                 DepositValueFunctor&& deposit_value_fn,
                                 bool composite) const
{
    using namespace amrex;

    AMREX_ASSERT(OK());
    AMREX_ASSERT(numParticlesOutOfRange(*this, 0) == 0);

    AMREX_ALWAYS_ASSERT(a_mf.nGrowVect().allGE(amrex::IntVect(1)));

    const auto& geom = Geom(a_lev);
    const auto plo = geom.ProbLoArray();
    const auto dxi = geom.InvCellSizeArray();
    const Real dx  = geom.CellSize(0);
    const Real dy  = geom.CellSize(1);
    const Box  domain = geom.Domain();
    const int  k_max  = domain.bigEnd(AMREX_SPACEDIM-1);
    const int  i_lower   = domain.smallEnd(0), i_upper = domain.bigEnd(0);
    const int  j_lower   = domain.smallEnd(1), j_upper = domain.bigEnd(1);
    const int  zbox_lo   = domain.smallEnd(AMREX_SPACEDIM-1);
    const bool wrap_along_x  = geom.isPeriodic(0);
    const bool wrap_along_y  = geom.isPeriodic(1);
    const bool wrap_along_z  = geom.isPeriodic(AMREX_SPACEDIM-1);

    iMultiFab owned;
    if (composite) {
        owned.define(a_mf.boxArray(), a_mf.DistributionMap(), 1, IntVect(1));
        owned.setVal(0);
        if (a_lev < finestLevel()) {
            iMultiFab exposed = makeFineMask(a_mf, ParticleBoxArray(a_lev+1),
                                             GetParGDB()->refRatio(a_lev), 1, 0);
            iMultiFab::Copy(owned, exposed, 0, 0, 1, 0);
        } else {
            owned.setVal(1, 0, 1, 0);
        }
        owned.FillBoundary(geom.periodicity());
    }

    a_mf.setVal(0.0);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (ParConstIterType pti(*this, a_lev); pti.isValid(); ++pti)
    {
        const int grid = pti.index();
        const auto& ptile = ParticlesAt(a_lev, pti);
        const auto& aos = ptile.GetArrayOfStructs();
        const int np = aos.numParticles();
        if (np == 0) { continue; }

        auto rho     = a_mf[grid].array();
        auto zheight_fn = a_nodal_z_coords[grid].array();
        const Array4<const int> valid = composite ? owned.const_array(grid) : Array4<const int>{};

        const auto ptd = ptile.getConstParticleTileData();

        ParallelFor(np, [=] AMREX_GPU_DEVICE (int i)
        {
            const auto& p = ptd.m_aos[i];
            if (p.id() <= 0) { return; }

            const Real pval = static_cast<Real>(deposit_value_fn(ptd, i));

            const Real lx = static_cast<Real>((p.pos(0) - plo[0]) * dxi[0]) + Real(0.5);
            const int  ix = static_cast<int>(Math::floor(lx)) - 1;
            const Real wx1 = lx - static_cast<Real>(ix + 1);
            const Real wx0 = Real(1.0) - wx1;

            const Real ly = static_cast<Real>((p.pos(1) - plo[1]) * dxi[1]) + Real(0.5);
            const int  iy = static_cast<int>(Math::floor(ly)) - 1;
            const Real wy1 = ly - static_cast<Real>(iy + 1);
            const Real wy0 = Real(1.0) - wy1;

            const int kz = static_cast<int>(amrex::Math::floor((p.pos(AMREX_SPACEDIM-1) - plo[AMREX_SPACEDIM-1])
                                                               * dxi[AMREX_SPACEDIM-1]));
            const int part_cell_i = static_cast<int>(Math::floor((p.pos(0) - plo[0]) * dxi[0]));
            const int part_cell_j = static_cast<int>(Math::floor((p.pos(1) - plo[1]) * dxi[1]));
            const Real fx  = static_cast<Real>((p.pos(0) - plo[0]) * dxi[0]) - static_cast<Real>(part_cell_i);
            const Real fy  = static_cast<Real>((p.pos(1) - plo[1]) * dxi[1]) - static_cast<Real>(part_cell_j);

            auto z_face_mf = [=] AMREX_GPU_DEVICE (int face_k_idx) -> Real {
                return zheight_fn(part_cell_i  , part_cell_j  , face_k_idx) * (Real(1.0)-fx) * (Real(1.0)-fy)
                     + zheight_fn(part_cell_i+1, part_cell_j  , face_k_idx) *            fx  * (Real(1.0)-fy)
                     + zheight_fn(part_cell_i  , part_cell_j+1, face_k_idx) * (Real(1.0)-fx) *            fy
                     + zheight_fn(part_cell_i+1, part_cell_j+1, face_k_idx) *            fx  *            fy;
            };

            const int zcell_hi_safe = amrex::min(k_max, zheight_fn.end[2] - 2);
            const int zcell_lo_safe = amrex::max(0,     zheight_fn.begin[2] + 1);

            const Real z_lo_face_k = z_face_mf(kz);
            const Real z_hi_face_k = z_face_mf(kz + 1);
            const Real zcenter_k = Real(0.5) * (z_lo_face_k + z_hi_face_k);

            const Real p_z = static_cast<Real>(ATMSIM::ParticleCoordMap::height_from_zeta(
                p.pos(0), p.pos(1), p.pos(AMREX_SPACEDIM-1),
                plo, dxi, zheight_fn));

            int  zcell_lo, zcell_hi;
            Real wgt_z_lo, wgt_z_hi;
            if (p_z >= zcenter_k) {
                zcell_lo = kz;
                zcell_hi = kz + 1;
                Real span;
                if (kz < zcell_hi_safe) {
                    const Real z_face_hi_outer    = z_face_mf(kz + 2);
                    const Real zcenter_hi = Real(0.5) * (z_hi_face_k + z_face_hi_outer);
                    span = zcenter_hi - zcenter_k;
                } else {
                    span = z_hi_face_k - z_lo_face_k;
                }
                wgt_z_hi = (p_z - zcenter_k) / span;
                wgt_z_lo = Real(1.0) - wgt_z_hi;
            } else {
                zcell_hi = kz;
                zcell_lo = kz - 1;
                Real span;
                if (kz > zcell_lo_safe) {
                    const Real z_face_lo_outer    = z_face_mf(kz - 1);
                    const Real zcenter_lo = Real(0.5) * (z_face_lo_outer + z_lo_face_k);
                    span = zcenter_k - zcenter_lo;
                } else {
                    span = z_hi_face_k - z_lo_face_k;
                }
                wgt_z_lo = (zcenter_k - p_z) / span;
                wgt_z_hi = Real(1.0) - wgt_z_lo;
            }

            auto cell_z_extent_fn = [=] AMREX_GPU_DEVICE (int ic, int jc, int kc) -> Real {
                return AtmSimParticleGeometry::cell_z_extent(zheight_fn, ic, jc, kc);
            };

            const Real reciprocal_cell_area = Real(1.0) / (dx * dy);

            Real weight = Real(1);
            if (composite) {
                weight = Real(0);
                for (int iz = 0; iz < 2; ++iz) {
                    const int kc = iz ? zcell_hi : zcell_lo;
                    const Real wz = iz ? wgt_z_hi : wgt_z_lo;
                    for (int jy = 0; jy < 2; ++jy) {
                        for (int jx = 0; jx < 2; ++jx) {
                            if (valid(ix+jx, iy+jy, kc)) {
                                weight += (jx ? wx1 : wx0) * (jy ? wy1 : wy0) * wz;
                            }
                        }
                    }
                }
                AMREX_ALWAYS_ASSERT(weight > Real(0));
            }

            auto deposit = [=] AMREX_GPU_DEVICE (int ic, int jc, int kc, Real horiz_weight, Real w_z)
            {
                if (horiz_weight == Real(0.0) || w_z == Real(0.0)) { return; }
                if (composite && !valid(ic,jc,kc)) { return; }

                const int dz_idx_i = wrap_along_x ? ic : amrex::max(i_lower, amrex::min(i_upper, ic));
                const int dz_idx_j = wrap_along_y ? jc : amrex::max(j_lower, amrex::min(j_upper, jc));
                const int dz_idx_k = amrex::max(zbox_lo, amrex::min(k_max, kc));
                const Real dz = cell_z_extent_fn(dz_idx_i, dz_idx_j, dz_idx_k);
                AMREX_ALWAYS_ASSERT(dz > Real(0.0));
                const Real rhs_term = pval * horiz_weight * w_z * reciprocal_cell_area / (dz * weight);
                Gpu::Atomic::AddNoRet(&rho(dz_idx_i, dz_idx_j, wrap_along_z ? kc : dz_idx_k, a_comp), rhs_term);
            };

            deposit(ix  , iy  , zcell_lo, wx0*wy0, wgt_z_lo);
            deposit(ix+1, iy  , zcell_lo, wx1*wy0, wgt_z_lo);
            deposit(ix  , iy+1, zcell_lo, wx0*wy1, wgt_z_lo);
            deposit(ix+1, iy+1, zcell_lo, wx1*wy1, wgt_z_lo);
            deposit(ix  , iy  , zcell_hi, wx0*wy0, wgt_z_hi);
            deposit(ix+1, iy  , zcell_hi, wx1*wy0, wgt_z_hi);
            deposit(ix  , iy+1, zcell_hi, wx0*wy1, wgt_z_hi);
            deposit(ix+1, iy+1, zcell_hi, wx1*wy1, wgt_z_hi);
        });
    }

    a_mf.SumBoundary(geom.periodicity());
}

#endif
