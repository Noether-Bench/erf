#include "ATMSIM.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"

using namespace amrex;

bool
ATMSIM::seam_flux_history_enabled ()
{
    static const bool enabled = [] {
        bool on = true;
        ParmParse("sim").query("iface_flux_log", on);
        return on;
    }();
    return enabled;
}

bool
ATMSIM::iface_flux_log_on (int crse_lev) const
{
    if (!seam_flux_history_enabled()) { return false; }
    if (crse_lev >= finest_level) { return false; }
    if (solveConfig.terrain_mode == TerrainKind::DeformingMesh ||
        solveConfig.terrain_mode == TerrainKind::EB) { return false; }
    for (int lev = crse_lev; lev <= crse_lev+1; ++lev) {
        if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) { return false; }
        if (solveConfig.stepping_scheme[lev] != IntegratorKind::Split_Implicit) { return false; }
    }
    return true;
}

ATMSIM::CoarseFineFluxArchive&
ATMSIM::iface_flux_log (int lev)
{
    AMREX_ASSERT(lev > 0);
    if (static_cast<int>(m_coarse_fine_flux_log.size()) <= lev) {
        m_coarse_fine_flux_log.resize(lev+1);
    }
    CoarseFineFluxArchive& H = m_coarse_fine_flux_log[lev];

    const BoxArray& fba = grids[lev];
    const DistributionMapping& fdm = dmap[lev];
    if (H.fba == fba && H.fdm == fdm) { return H; }

    H = CoarseFineFluxArchive{};
    H.fba = fba;
    H.fdm = fdm;

    const Box& fdom = geom[lev].Domain();
    const IntVect rr = refRatio(lev-1);

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        BoxList slabs;
        BoxList cells;
        Vector<int> owner;
        for (int n = 0; n < fba.size(); ++n) {
            const Box& b = fba[n];
            for (int side = 0; side < 2; ++side) {
                const int kc = (side == 0) ? b.smallEnd(dir) - 1 : b.bigEnd(dir) + 1;
                const int kf = (side == 0) ? b.smallEnd(dir)     : b.bigEnd(dir) + 1;
                int shift = 0;
                if (kc < fdom.smallEnd(dir) || kc > fdom.bigEnd(dir)) {
                    if (!geom[lev].isPeriodic(dir)) { continue; }
                    shift = (kc < fdom.smallEnd(dir)) ? fdom.length(dir) : -fdom.length(dir);
                }
                Box outside(b);
                outside.setRange(dir, kc + shift);

                for (Box f : fba.complementIn(outside)) {
                    f.shift(dir, -shift);
                    f.surroundingNodes(dir);
                    f.setRange(dir, kf);

                    Box slab = amrex::coarsen(f, rr);

                    if (dir < 2) {
                        const int ic = slab.smallEnd(dir);
                        Box c = amrex::convert(slab, IntVect::TheZeroVector());
                        c.setRange(dir, (side == 0) ? ic - 1 : ic);
                        cells.push_back(c);
                        H.strip_side_idx[dir].push_back(side);
                    }

                    for (int t = 0; t < AMREX_SPACEDIM; ++t) {
                        if (t != dir) { slab.grow(t, 1); }
                    }
                    slabs.push_back(slab);
                    owner.push_back(fdm[n]);
                    H.strip_box_idx[dir].push_back(n);
                    H.strip_face_boxes[dir].push_back(f);
                }
            }
        }
        if (!slabs.isEmpty()) {
            H.sba[dir] = BoxArray(slabs);
            H.sdm[dir] = DistributionMapping(owner);
            if (dir < 2) { H.cba[dir] = BoxArray(cells); }
        }
    }

    const bool fine_momentum_on = iface_momentum_enabled(lev);
    for (int dir = (fine_momentum_on) ? 2 : 0; dir < AMREX_SPACEDIM; ++dir) {
        H.tgt[dir].define(convert(fba, IntVect::TheDimensionVector(dir)), fdm, 2, 0);
    }
    H.tgt_vface_mf.define(convert(fba, IntVect::TheDimensionVector(2)), fdm, 1, 0);

    if (fine_momentum_on) {
        const IntVect ng = vars_next[lev][Vars::cons].nGrowVect();
        for (int dir = 0; dir < 2; ++dir) {
            H.cmp[dir].define(convert(fba, IntVect::TheDimensionVector(dir)), fdm, 2, ng);
            H.cmp[dir].setVal(zero);
            for (int s = 0; s < static_cast<int>(H.strip_face_boxes[dir].size()); ++s) {
                const int n = H.strip_box_idx[dir][s];
                if (fdm[n] != ParallelDescriptor::MyProc()) { continue; }
                const Real flag = (H.strip_side_idx[dir][s] == 0) ? one : -one;
                const Array4<Real> cmp = H.cmp[dir].array(n);
                ParallelFor(H.strip_face_boxes[dir][s], [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    cmp(i,j,k,1) = flag;
                });
            }
            H.cmp[dir].FillBoundary(1, 1, geom[lev].periodicity());
        }
    }

    return H;
}

void
ATMSIM::iface_flux_log_add (int crse_lev, int acoustic_step_index, int n_inner_steps, Real t_begin_val, Real t_finish,
                             const Array<MultiFab, AMREX_SPACEDIM>& rec,
                             const MultiFab& rho_w_before, const MultiFab& rho_w_after)
{
    CoarseFineFluxArchive& H = iface_flux_log(crse_lev+1);
    const Periodicity& period = geom[crse_lev].periodicity();

    if (acoustic_step_index == 0) {
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            H.flux[dir].clear();
            H.flux[dir].resize(n_inner_steps);
        }
        H.rho_zface_store.clear();
        H.rho_zface_store.resize(n_inner_steps+1);
        H.time.assign(n_inner_steps+1, Real(0));
        H.time[0] = t_begin_val;
        if (!H.sba[2].empty()) {
            H.rho_zface_store[0].define(H.sba[2], H.sdm[2], 1, 0);
            H.rho_zface_store[0].setVal(zero);
            H.rho_zface_store[0].ParallelCopy(rho_w_before, 0, 0, 1, IntVect(0), IntVect(0), period);
        }
    }
    H.complete = false;
    if (static_cast<int>(H.flux[0].size()) != n_inner_steps) { return; }

    const int first_flux_dir = iface_momentum_enabled(crse_lev+1) ? 2 : 0;
    for (int dir = first_flux_dir; dir < AMREX_SPACEDIM; ++dir) {
        if (H.sba[dir].empty()) { continue; }
        MultiFab& f = H.flux[dir][acoustic_step_index];
        f.define(H.sba[dir], H.sdm[dir], 1, 0);
        f.setVal(zero);
        f.ParallelCopy(rec[dir], 0, 0, 1, IntVect(0), IntVect(0), period);
    }
    if (!H.sba[2].empty()) {
        MultiFab& w = H.rho_zface_store[acoustic_step_index+1];
        w.define(H.sba[2], H.sdm[2], 1, 0);
        w.setVal(zero);
        w.ParallelCopy(rho_w_after, 0, 0, 1, IntVect(0), IntVect(0), period);
    }
    H.time[acoustic_step_index+1] = t_finish;
    H.complete = (acoustic_step_index == n_inner_steps-1);
}

void
ATMSIM::iface_flux_log_targets (int lev, Real t_begin_val, Real t_finish)
{
    CoarseFineFluxArchive& H = iface_flux_log(lev);
    if (!H.complete) {
        Abort("iface_flux_log_targets: the coarse level has not recorded its substeps");
    }

    const int n_inner_steps = static_cast<int>(H.time.size()) - 1;
    const Real subinterval_duration = t_finish - t_begin_val;
    Vector<Real> wgt(n_inner_steps, Real(0));
    Real wsum = Real(0);
    for (int m = 0; m < n_inner_steps; ++m) {
        Real overlap = amrex::min(H.time[m+1], t_finish) - amrex::max(H.time[m], t_begin_val);
        wgt[m] = amrex::max(overlap, Real(0)) / subinterval_duration;
        wsum += wgt[m];
    }
    if (std::abs(wsum - one) > Real(1.e-6)) {
        Abort("iface_flux_log_targets: the substep is not inside the coarse level's last stage");
    }

    int mw = 0;
    while (mw < n_inner_steps-1 && H.time[mw+1] < t_finish) { ++mw; }
    Real fw = (t_finish - H.time[mw]) / (H.time[mw+1] - H.time[mw]);
    fw = amrex::min(amrex::max(fw, Real(0)), one);

    const IntVect rr = refRatio(lev-1);
    const Box& cdom = geom[lev-1].Domain();
    const GpuArray<int, AMREX_SPACEDIM> per {AMREX_D_DECL(geom[lev-1].isPeriodic(0),
                                                          geom[lev-1].isPeriodic(1),
                                                          geom[lev-1].isPeriodic(2))};

    const int first_flux_dir = iface_momentum_enabled(lev) ? 2 : 0;
    for (int dir = first_flux_dir; dir < AMREX_SPACEDIM; ++dir) {
        H.tgt[dir].setVal(zero);
    }
    H.tgt_vface_mf.setVal(zero);
    for (int dir = first_flux_dir; dir < AMREX_SPACEDIM; ++dir) {
        if (H.sba[dir].empty()) { continue; }
        const bool is_vertical = (dir == 2);
        for (MFIter mfi(H.flux[dir][0]); mfi.isValid(); ++mfi) {
            const Box& sbx = mfi.validbox();
            FArrayBox avg_box(sbx, is_vertical ? 2 : 1, The_Async_Arena());
            const Array4<Real> avg = avg_box.array();
            ParallelFor(sbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                avg(i,j,k,0) = zero;
            });
            for (int m = 0; m < n_inner_steps; ++m) {
                if (wgt[m] == Real(0)) { continue; }
                const Real w = wgt[m];
                const Array4<const Real> f = H.flux[dir][m].const_array(mfi);
                ParallelFor(sbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    avg(i,j,k,0) += w * f(i,j,k);
                });
            }
            if (is_vertical) {
                const Array4<const Real> w0 = H.rho_zface_store[mw  ].const_array(mfi);
                const Array4<const Real> w1 = H.rho_zface_store[mw+1].const_array(mfi);
                ParallelFor(sbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    avg(i,j,k,1) = (one - fw) * w0(i,j,k) + fw * w1(i,j,k);
                });
            }

            const int n = H.strip_box_idx[dir][mfi.index()];
            const Array4<Real> tgt   = H.tgt[dir].array(n);
            const Array4<Real> tgt_vface_mf = H.tgt_vface_mf.array(n);
            const int ncomp = is_vertical ? 2 : 1;

            ParallelFor(H.strip_face_boxes[dir][mfi.index()], [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int fi[3] = {i, j, k};
                GpuArray<int, 3> ci;
                GpuArray<Real, 3> off;
                for (int t = 0; t < 3; ++t) {
                    ci[t]  = amrex::coarsen(fi[t], rr[t]);
                    off[t] = (t == dir) ? Real(0)
                           : (Real(fi[t] - ci[t]*rr[t]) + half_value) / Real(rr[t]) - half_value;
                }
                for (int c = 0; c < ncomp; ++c) {
                    const Real a0 = avg(ci[0],ci[1],ci[2],c);
                    Real val = a0;
                    for (int t = 0; t < 3; ++t) {
                        if (t == dir || rr[t] == 1) { continue; }
                        const bool lower_neighbor_ok = per[t] || ci[t]-1 >= cdom.smallEnd(t);
                        const bool upper_neighbor_ok = per[t] || ci[t]+1 <= cdom.bigEnd(t);
                        if (!lower_neighbor_ok || !upper_neighbor_ok) { continue; }
                        int cm[3] = {ci[0], ci[1], ci[2]}; cm[t] -= 1;
                        int cp[3] = {ci[0], ci[1], ci[2]}; cp[t] += 1;
                        const Real dl = a0 - avg(cm[0],cm[1],cm[2],c);
                        const Real dr = avg(cp[0],cp[1],cp[2],c) - a0;
                        Real slope = Real(0);
                        if (dl*dr > Real(0)) {
                            const Real dc = half_value * (dl + dr);
                            slope = amrex::min(amrex::Math::abs(dc), Real(2)*amrex::Math::abs(dl), Real(2)*amrex::Math::abs(dr));
                            slope = (dc > Real(0)) ? slope : -slope;
                        }
                        val += slope * off[t];
                    }
                    if (c == 0) {
                        tgt(i,j,k,0) = val;
                        tgt(i,j,k,1) = one;
                    } else {
                        tgt_vface_mf(i,j,k) = val;
                    }
                }
            });
        }
    }
}

namespace {

void
find_time_interval (const Vector<double>& times, double t, int& m, Real& f)
{
    const int n = static_cast<int>(times.size()) - 1;
    const double tol = 1.e-6 * (times[n] - times[0]);
    if (t < times[0] - tol || t > times[n] + tol) {
        Abort("fine_momentum_coupled: the time is not inside the coarse level's last stage");
    }
    m = 0;
    while (m < n-1 && times[m+1] < t) { ++m; }
    const double fd = (t - times[m]) / (times[m+1] - times[m]);
    f = static_cast<Real>(amrex::min(amrex::max(fd, 0.0), 1.0));
}

}

bool
ATMSIM::iface_momentum_enabled (int lev) const
{
    return lev > 0 && lev <= finest_level && solveConfig.fine_momentum_coupled(lev);
}

std::array<const MultiFab*,2>
ATMSIM::iface_side_arrays (int lev, const MultiFab& cons)
{
    if (!iface_momentum_enabled(lev) ||
        cons.DistributionMap() != dmap[lev] || !cons.boxArray().CellEqual(grids[lev])) {
        return {nullptr, nullptr};
    }
    CoarseFineFluxArchive& H = iface_flux_log(lev);
    return {&H.cmp[0], &H.cmp[1]};
}

void
ATMSIM::iface_momentum_snapshot_store (int crse_lev, const BoxArray& cba, const DistributionMapping& sdm,
                             MultiFab& out, const MultiFab& cons)
{
    const Periodicity& period = geom[crse_lev].periodicity();
    const bool moisture_flag = (solveConfig.moist_physics_kind != MoistureScheme::None);

    MultiFab tmp(cba, sdm, 4, 0);
    tmp.setVal(zero);
    tmp.ParallelCopy(cons, ConsDensity_comp, 0, 2, IntVect(0), IntVect(0), period);
    if (moisture_flag) {
        tmp.ParallelCopy(cons, RhoMoist1_comp, 2, 1, IntVect(0), IntVect(0), period);
    }
    tmp.ParallelCopy(background_state[crse_lev], ReferenceProfile::pbase_comp, 3, 1, IntVect(0), IntVect(0), period);

    out.define(cba, sdm, 3, 0);
    for (MFIter mfi(out); mfi.isValid(); ++mfi) {
        const Array4<const Real> t = tmp.const_array(mfi);
        const Array4<      Real> o = out.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real qv = (moisture_flag) ? t(i,j,k,2) / t(i,j,k,0) : zero;
            o(i,j,k,0) = getPressureFromRhoTheta(t(i,j,k,1), qv) - t(i,j,k,3);
            o(i,j,k,1) = t(i,j,k,1);
            o(i,j,k,2) = qv;
        });
    }
}

void
ATMSIM::iface_momentum_log (int crse_lev, int acoustic_step_index, int n_inner_steps, double t_begin_val, double t_finish,
                              const MultiFab& q_cell_prev, const MultiFab& q_cell_next, bool substeps)
{
    CoarseFineFluxArchive& H = iface_flux_log(crse_lev+1);
    H.uses_substeps = substeps;

    if (acoustic_step_index == 0) {
        for (int dir = 0; dir < 2; ++dir) {
            H.cell[dir].clear();
            H.cell[dir].resize(n_inner_steps+1);
        }
        H.sub_times.assign(n_inner_steps+1, 0.0);
        H.sub_times[0] = t_begin_val;
        for (int dir = 0; dir < 2; ++dir) {
            if (H.cba[dir].empty()) { continue; }
            iface_momentum_snapshot_store(crse_lev, H.cba[dir], H.sdm[dir], H.cell[dir][0], q_cell_prev);
        }
    }
    H.record_is_filled = false;
    if (static_cast<int>(H.sub_times.size()) != n_inner_steps+1) { return; }

    for (int dir = 0; dir < 2; ++dir) {
        if (H.cba[dir].empty()) { continue; }
        iface_momentum_snapshot_store(crse_lev, H.cba[dir], H.sdm[dir], H.cell[dir][acoustic_step_index+1], q_cell_next);
    }
    H.sub_times[acoustic_step_index+1] = t_finish;
    H.record_is_filled = (acoustic_step_index == n_inner_steps-1);
}

void
ATMSIM::iface_momentum_applied_log (int crse_lev, const MultiFab& cons)
{
    CoarseFineFluxArchive& H = iface_flux_log(crse_lev+1);
    for (int dir = 0; dir < 2; ++dir) {
        if (H.cba[dir].empty()) { continue; }
        iface_momentum_snapshot_store(crse_lev, H.cba[dir], H.sdm[dir], H.applied[dir], cons);
    }
}

void
ATMSIM::iface_momentum_pressure_grad (int lev, double rk_stage_time, const MultiFab& cons, const MultiFab& base,
                             Vector<MultiFab>& pressure_grad_set, bool final_stage_flag, bool substeps,
                             double t_steps_now, double step_duration)
{
    CoarseFineFluxArchive& H = iface_flux_log(lev);
    if (!H.record_is_filled) {
        Abort("iface_momentum_pressure_grad: the coarse level has not recorded its substeps");
    }

    struct BlendTerm { int m; Real w; bool ext; };
    Vector<BlendTerm> terms;
    bool use_applied_flux = false;
    if (final_stage_flag && !H.uses_substeps) {
        use_applied_flux = true;
        for (int dir = 0; dir < 2; ++dir) {
            if (!H.cba[dir].empty() && !H.applied[dir].ok()) {
                Abort("iface_momentum_pressure_grad: the coarse level has not recorded the pressure of its last stage");
            }
        }
    } else if (final_stage_flag && !substeps) {
        const int n_inner_steps = static_cast<int>(H.sub_times.size()) - 1;
        const double t0 = t_steps_now;
        const double t1 = t_steps_now + step_duration;
        const double tol = 1.e-6 * (H.sub_times[n_inner_steps] - H.sub_times[0]);
        if (t0 < H.sub_times[0] - tol || t1 > H.sub_times[n_inner_steps] + tol) {
            Abort("iface_momentum_pressure_grad: the step is not inside the coarse level's last stage");
        }
        for (int k = 0; k < n_inner_steps; ++k) {
            const double ov = amrex::min(t1, H.sub_times[k+1]) - amrex::max(t0, H.sub_times[k]);
            if (ov > 0.0) { terms.push_back({k, static_cast<Real>(ov / step_duration), true}); }
        }
    } else {
        int m;
        Real f;
        find_time_interval(H.sub_times, rk_stage_time, m, f);
        terms.push_back({m,   one - f, false});
        terms.push_back({m+1, f,       false});
    }

    const IntVect rr = refRatio(lev-1);
    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom[lev].InvCellSizeArray();
    const bool moisture_flag = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const Real damp_coef = solveConfig.damp_coef;

    for (int dir = 0; dir < 2; ++dir) {
        if (H.cba[dir].empty()) { continue; }
        const Real coarse_fine_gradient_scale = dxInv[dir] * Real(2) / Real(rr[dir] + 1);
        MultiFab& pressure_grad_mf = pressure_grad_set[(dir == 0) ? PressureGradIds::gpx : PressureGradIds::gpy];
        const MultiFab& map_factor_mf = *mapfac[lev][(dir == 0) ? MapFactorField::u_x : MapFactorField::v_y];

        for (MFIter mfi(H.cell[dir][0]); mfi.isValid(); ++mfi) {
            const int n    = H.strip_box_idx[dir][mfi.index()];
            const int side = H.strip_side_idx[dir][mfi.index()];
            const Box& faces = H.strip_face_boxes[dir][mfi.index()];
            const Array4<      Real> gp = pressure_grad_mf.array(n);
            const Array4<const Real> cs = cons.const_array(n);
            const Array4<const Real> b  = base.const_array(n);
            const Array4<const Real> mf = map_factor_mf.const_array(n);

            if (use_applied_flux) {
                const Array4<const Real> ap = H.applied[dir].const_array(mfi);
                ParallelFor(faces, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    IntVect ci(amrex::coarsen(i, rr[0]), amrex::coarsen(j, rr[1]), amrex::coarsen(k, rr[2]));
                    if (side == 0) { ci[dir] -= 1; }
                    gp(i,j,k) = ap(ci,0);
                });
            } else {
                ParallelFor(faces, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    gp(i,j,k) = zero;
                });
                for (const BlendTerm& t : terms) {
                    const Array4<const Real> a = H.cell[dir][t.m].const_array(mfi);
                    const Array4<const Real> l = H.cell[dir][(t.m > 0) ? t.m-1 : 0].const_array(mfi);
                    const Real w = t.w;
                    const bool ext = t.ext;
                    const Real beta = (t.m > 0) ? damp_coef : Real(0);
                    ParallelFor(faces, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        IntVect ci(amrex::coarsen(i, rr[0]), amrex::coarsen(j, rr[1]), amrex::coarsen(k, rr[2]));
                        if (side == 0) { ci[dir] -= 1; }
                        Real pc = a(ci,0);
                        if (ext) {
                            const Real qv  = a(ci,2);
                            const Real p0  = getPressureFromRhoTheta(a(ci,1), qv) - a(ci,0);
                            const Real rte = a(ci,1) + beta * (a(ci,1) - l(ci,1));
                            pc = getPressureFromRhoTheta(rte, qv) - p0;
                        }
                        gp(i,j,k) += w * pc;
                    });
                }
            }

            ParallelFor(faces, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                IntVect fc(i, j, k);
                if (side != 0) { fc[dir] -= 1; }

                const Real qv = (moisture_flag) ? cs(fc,RhoMoist1_comp) / cs(fc,ConsDensity_comp) : zero;
                const Real pf = getPressureFromRhoTheta(cs(fc,RhoPotTemp_comp), qv) - b(fc,ReferenceProfile::pbase_comp);
                const Real pc = gp(i,j,k);

                gp(i,j,k) = ((side == 0) ? (pf - pc) : (pc - pf)) * coarse_fine_gradient_scale * mf(i,j,0);
            });
        }
    }
}

void
ATMSIM::iface_momentum_target_set (int lev, double rk_stage_time, double t_substep, double fast_timestep, bool extrap, Real damp_coef,
                               bool final_stage_flag)
{
    CoarseFineFluxArchive& H = iface_flux_log(lev);
    if (!H.record_is_filled) {
        Abort("iface_momentum_target_set: the coarse level has not recorded its substeps");
    }

    if (final_stage_flag && !H.uses_substeps) {
        for (int dir = 0; dir < 2; ++dir) {
            if (H.cba[dir].empty()) { continue; }
            for (MFIter mfi(H.cell[dir][0]); mfi.isValid(); ++mfi) {
                const Array4<Real> cmp = H.cmp[dir].array(H.strip_box_idx[dir][mfi.index()]);
                ParallelFor(H.strip_face_boxes[dir][mfi.index()], [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    cmp(i,j,k,0) = zero;
                });
            }
        }
        return;
    }

    int ms;
    Real fs;
    find_time_interval(H.sub_times, rk_stage_time, ms, fs);

    struct BlendTerm { int m; Real w; Real weight_lag; };
    Vector<BlendTerm> terms;
    if (H.uses_substeps) {
        const int n_inner_steps = static_cast<int>(H.sub_times.size()) - 1;
        const double t0 = t_substep;
        const double t1 = t_substep + fast_timestep;
        const double tol = 1.e-6 * (H.sub_times[n_inner_steps] - H.sub_times[0]);
        if (t0 < H.sub_times[0] - tol || t1 > H.sub_times[n_inner_steps] + tol) {
            Abort("iface_momentum_target_set: the substep is not inside the coarse level's last stage");
        }
        for (int k = 0; k < n_inner_steps; ++k) {
            const double ov = amrex::min(t1, H.sub_times[k+1]) - amrex::max(t0, H.sub_times[k]);
            if (ov <= 0.0) { continue; }
            const Real w = static_cast<Real>(ov / fast_timestep);
            if (k == 0) {
                terms.push_back({k, w, Real(0)});
            } else {
                terms.push_back({k, w * (one + damp_coef), -w * damp_coef});
            }
        }
    } else {
        int m1, m0 = 0;
        Real f1, f0 = Real(0);
        find_time_interval(H.sub_times, t_substep, m1, f1);
        const Real e = (extrap) ? damp_coef : Real(0);
        terms.push_back({m1+1, (one + e) * f1, Real(0)});
        terms.push_back({m1,   (one + e) * (one - f1), Real(0)});
        if (extrap) {
            find_time_interval(H.sub_times, t_substep - fast_timestep, m0, f0);
            terms.push_back({m0+1, -e * f0, Real(0)});
            terms.push_back({m0,   -e * (one - f0), Real(0)});
        }
    }

    const IntVect rr = refRatio(lev-1);

    for (int dir = 0; dir < 2; ++dir) {
        if (H.cba[dir].empty()) { continue; }

        for (MFIter mfi(H.cell[dir][0]); mfi.isValid(); ++mfi) {
            const int n    = H.strip_box_idx[dir][mfi.index()];
            const int side = H.strip_side_idx[dir][mfi.index()];
            const Box& faces = H.strip_face_boxes[dir][mfi.index()];
            const Array4<const Real> s0 = H.cell[dir][ms  ].const_array(mfi);
            const Array4<const Real> s1 = H.cell[dir][ms+1].const_array(mfi);
            const Array4<      Real> cmp = H.cmp[dir].array(n);

            ParallelFor(faces, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                IntVect ci(amrex::coarsen(i, rr[0]), amrex::coarsen(j, rr[1]), amrex::coarsen(k, rr[2]));
                if (side == 0) { ci[dir] -= 1; }
                cmp(i,j,k,0) = -((one - fs) * s0(ci,1) + fs * s1(ci,1));
            });

            for (const BlendTerm& t : terms) {
                const Array4<const Real> a = H.cell[dir][t.m].const_array(mfi);
                const Array4<const Real> l = H.cell[dir][(t.m > 0) ? t.m-1 : 0].const_array(mfi);
                const Real w = t.w;
                const Real weight_lag = t.weight_lag;
                ParallelFor(faces, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    IntVect ci(amrex::coarsen(i, rr[0]), amrex::coarsen(j, rr[1]), amrex::coarsen(k, rr[2]));
                    if (side == 0) { ci[dir] -= 1; }
                    cmp(i,j,k,0) += w * a(ci,1) + weight_lag * l(ci,1);
                });
            }

            ParallelFor(faces, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                IntVect ci(amrex::coarsen(i, rr[0]), amrex::coarsen(j, rr[1]), amrex::coarsen(k, rr[2]));
                if (side == 0) { ci[dir] -= 1; }
                const Real qv = (one - fs) * s0(ci,2) + fs * s1(ci,2);
                cmp(i,j,k,0) *= (one + vapor_over_dry_r * qv);
            });
        }
    }
}
