#include "ATMSIM.H"
#include "ATMSIM_ImmersedWallCell.H"
#include "ATMSIM_ImmersedBuildingMasks.H"
#include "AtmSim_LengthScaleCellSize.H"
#include "ATMSIM_Utils.H"
#include <AMReX_GMRES.H>

using namespace amrex;

void ATMSIM::make_immersed_projection_sigma (int lev, Real step_size, Array<MultiFab,AMREX_SPACEDIM>& sigma)
{
    BL_PROFILE("ATMSIM::make_immersed_projection_sigma()");

    AMREX_ALWAYS_ASSERT(blank_mf_list[lev]);
    const MultiFab& tb = *blank_mf_list[lev];
    const MultiFab* terrain_blank_face[AMREX_SPACEDIM] = {blank_xface_list[lev].get(),
                                               blank_yface_list[lev].get(),
                                               blank_zface_list[lev].get()};

    iMultiFab inside(grids[lev], dmap[lev], 1, 1);
    inside.setVal(0);
    inside.setVal(1, 0, 1, 0);
    inside.FillBoundary(geom[lev].periodicity());

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        sigma[dir].define(convert(grids[lev], IntVect::TheDimensionVector(dir)), dmap[lev], 1, 0);
    }

    const auto len = CellSpacingArray(geom[lev]);
    const Real solid_drag_rate    = solveConfig.immersed_cd_momentum / std::pow(len[0]*len[1]*len[2], one/three);
    const bool varying_dz      = (solveConfig.grid_kind != MeshType::UniformSpacing);
    const Real immersed_drag_coeff   = solveConfig.immersed_cd_momentum;
    const Real dxdy          = len[0]*len[1];
    const Real small_volfrac = solveConfig.immersed_small_volfrac;
    const bool use_monin_obukhov      = solveConfig.immersed_use_most;
    const bool fractional_wall_stress = solveConfig.immersed_fraction_stress;
    const bool building_mask = (solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);
    const bool cross_span      = solveConfig.immersed_snap_partial_cells;
    const int  domain_vert_lo = geom[lev].Domain().smallEnd(2);
    const int  domain_k_hi = geom[lev].Domain().bigEnd(2);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(tb, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Array4<const Real> t  = tb.const_array(mfi);
        const Array4<const int>  in = inside.const_array(mfi);
        const Array4<const Real> zc = (varying_dz) ? z_phys_center[lev]->const_array(mfi) : Array4<const Real>{};

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            const int io = (dir == 0) ? 1 : 0;
            const int jo = (dir == 1) ? 1 : 0;
            const int ko = (dir == 2) ? 1 : 0;
            const Array4<const Real> tf = (terrain_blank_face[dir]) ? terrain_blank_face[dir]->const_array(mfi) : Array4<const Real>{};
            const Array4<Real>       sg = sigma[dir].array(mfi);

            if (building_mask) {
                ParallelFor(mfi.nodaltilebox(dir), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (in(i,j,k) == 0 || in(i-io,j-jo,k-ko) == 0) {
                        sg(i,j,k) = one;
                        return;
                    }
                    Real w;
                    if (dir == 0) {
                        const bld_masks::HorizFaceBlank f = bld_masks::sample_horiz_plane<0>(t, tf, i, j, k, domain_vert_lo, cross_span, small_volfrac);
                        w = bld_masks::implicit_blend(bld_masks::compute_horiz_weights(f, use_monin_obukhov, cross_span).linear(f.t), f.raw);
                    } else if (dir == 1) {
                        const bld_masks::HorizFaceBlank f = bld_masks::sample_horiz_plane<1>(t, tf, i, j, k, domain_vert_lo, cross_span, small_volfrac);
                        w = bld_masks::implicit_blend(bld_masks::compute_horiz_weights(f, use_monin_obukhov, cross_span).linear(f.t), f.raw);
                    } else {
                        const bld_masks::VertFaceBlank f = bld_masks::sample_vert_plane(t, tf, i, j, k, cross_span, small_volfrac);
                        w = bld_masks::implicit_blend(bld_masks::compute_vert_weights(f, k >= domain_vert_lo + 1, use_monin_obukhov, cross_span).linear(f.t), f.raw);
                    }
                    const Real rs = (zc) ? immersed_drag_coeff / std::pow(dxdy*(zc(i,j,k) - zc(i,j,k-1)), one/three)
                                         : solid_drag_rate;
                    sg(i,j,k) = one / (one + step_size * w * rs);
                });
                continue;
            }

            ParallelFor(mfi.nodaltilebox(dir), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (in(i,j,k) == 0 || in(i-io,j-jo,k-ko) == 0) {
                    sg(i,j,k) = one;
                    return;
                }
                auto face_blank_value = [=] (int kk) -> Real {
                    const int kc = amrex::min(amrex::max(kk, domain_vert_lo), domain_k_hi);
                    const Real b = (tf) ? tf(i,j,kc) : half_value * (t(i,j,kc) + t(i-io,j-jo,kc-ko));
                    return (b < small_volfrac) ? zero : b;
                };
                const Real b = face_blank_value(k);
                const bool wall = (dir < 2) && use_monin_obukhov &&
                                  (fractional_wall_stress ? immersed_wall::is_transition_cell(small_volfrac, face_blank_value(k-1), b, face_blank_value(k+1))
                                                   : ((b > zero) && (b < one) && (face_blank_value(k+1) == zero)));
                const Real rs   = (zc) ? immersed_drag_coeff / std::pow(dxdy*(zc(i,j,k) - zc(i,j,k-1)), one/three)
                                       : solid_drag_rate;
                const Real rate = wall ? zero : b * rs;
                sg(i,j,k) = one / (one + step_size * rate);
            });
        }
    }
}

void ATMSIM::solve_immersed_gmres (int lev, const Box& subdomain, MultiFab& rhs, MultiFab& phi,
                               Array<MultiFab,AMREX_SPACEDIM>& fluxes,
                               Array<MultiFab const*,AMREX_SPACEDIM> const& sigma)
{
    amrex::ignore_unused(lev, rhs, phi, fluxes, sigma);
    amrex::Abort("solve_immersed_gmres needs a build with FFT; sim.immersed_implicit_projection uses multigrid without it");

    ApplyPhiBoundary(lev, phi, subdomain);
}

void ATMSIM::solve_with_krylov (int lev, const Box& subdomain, MultiFab& rhs, MultiFab& phi,
                            Array<MultiFab,AMREX_SPACEDIM>& fluxes,
                            MultiFab& xarea_sub, MultiFab& yarea_sub, MultiFab& zarea_sub,
                            MultiFab& jacobian_det_sub, MultiFab& znd_sub_mf,
                            const MultiFab& sub_u_xface, const MultiFab& sub_v_yface)
{
    amrex::ignore_unused(lev, rhs, phi, fluxes, xarea_sub, yarea_sub, zarea_sub, jacobian_det_sub, znd_sub_mf, sub_u_xface, sub_v_yface);

    ApplyPhiBoundary(lev, phi, subdomain, true);
}

Gpu::DeviceVector<Real> ATMSIM::extract_sub_dz (int lev, const Box& subdomain)
{
    const int klo = subdomain.smallEnd(2);
    Vector<Real> sub_vert_spacing_h(subdomain.length(2));
    for (int k = klo; k <= subdomain.bigEnd(2); k++) {
        sub_vert_spacing_h[k-klo] = stretch_dz_host[lev][k];
    }
    Gpu::DeviceVector<Real> dz_device(sub_vert_spacing_h.size());
    Gpu::copy(Gpu::hostToDevice, sub_vert_spacing_h.begin(), sub_vert_spacing_h.end(), dz_device.begin());
    return dz_device;
}
