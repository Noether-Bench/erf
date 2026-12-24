
#include <AMReX_MultiFab.H>

#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_IndexMap.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_TurbulenceState.H"
#include "ATMSIM_PBLModels.H"

#include "ATMSIM_MYNNEDMFDriver.H"
#include "ATMSIM_MYNNEDMFState.H"

#include <cmath>

using namespace amrex;
using namespace twohalf_edmf;

namespace {

struct InputSlots {
    enum { dz = 0, u, v, w, th, tk, p, pressure_ratio_pow, rho, sqv, sqc, sqi, qke, qnc, qni, rad_heating, NumComps };
};

struct ExchangeSlots {
    enum { m = 0, h, q, NumComps };
};

struct TendencySlots {
    enum { du = 0, dv, dth, dqv, dqc, dqi, dq_cloud_number, dq_ice_number, NumComps };
};

void
process_columns (Real dt,
             const MultiFab& xvel, const MultiFab& yvel, const MultiFab* zvel,
             const MultiFab& state_working, MultiFab* mixCoeffMf,
             MultiFab* cons_updated, MultiFab* du_cell_mf, MultiFab* dv_cell_mf,
             const Geometry& geom, SurfaceBoundary& FaceLayers,
             bool moisture_active, int level,
             const MultiFab* z_phys_nd,
             const MoistureSlots& humid_indices,
             const MultiFab* heat_rate_mf,
             PblStateStore& eddy_nut_arr)
{
    const bool want_tendencies = (cons_updated != nullptr);
    AMREX_ALWAYS_ASSERT(want_tendencies ? (du_cell_mf && dv_cell_mf) : (mixCoeffMf != nullptr));

    eddy_nut_arr.allocate_if_needed(state_working.boxArray(), state_working.DistributionMap());
    const PblEddyMfOptions opt  = eddy_nut_arr.options();
    PblEddyMfConstants c        = eddy_nut_arr.constants();
    if (c.air_state == PblEddyMfThermo::ATMSIM) { c.stab_fns = FaceLayers.stability_functions(); }

    const Box& domain = geom.Domain();
    const int klo = domain.smallEnd(2);
    const int nz  = domain.length(2);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nz >= 3, "sim.pbl_scheme = TWOHALF_EDMF needs at least 3 cells in z");
    const Real z_cell_spacing = geom.CellSize(2);
    const Real horiz_cell_size = std::sqrt(geom.CellSize(0)*geom.CellSize(1));
    const bool has_nodal_z = (z_phys_nd != nullptr);
    const bool has_vert_vel    = (zvel != nullptr);
    const bool use_topdown_heat  = (opt.top_down_mix_mode > 0) && (heat_rate_mf != nullptr);

    const int iqv = moisture_active ? humid_indices.qv : MoistureSlots::absent;
    const int iqc = moisture_active ? humid_indices.qc : MoistureSlots::absent;
    const int iqi = moisture_active ? humid_indices.qi : MoistureSlots::absent;
    const int inc = moisture_active ? humid_indices.nc : MoistureSlots::absent;
    const int ini = moisture_active ? humid_indices.ni : MoistureSlots::absent;
    const bool condensate_mix_on = opt.cloud_mix_mode > 0;
    const bool number_mix_on    = condensate_mix_on && opt.scalar_mixing_mode > 0;

    MYNNSpeciesSwitches flag;
    flag.qc  = (iqc >= 0);
    flag.qi  = (iqi >= 0);
    flag.qnc = (inc >= 0);
    flag.qni = (ini >= 0);

    constexpr int tracer_slot_count = NTRACERS + 1;
    amrex::GpuArray<int, tracer_slot_count> tracer_index_list{};
    int tracer_count = 0;
    if (want_tendencies && eddy_nut_arr.tracer_mix_on()) {
        for (int n = 0; n < NTRACERS; ++n) { tracer_index_list[tracer_count++] = RhoTracer_comp + n; }
        if (moisture_active && humid_indices.nn >= 0) { tracer_index_list[tracer_count++] = humid_indices.nn; }
    }

    MultiFab* fric_vel_mf = FaceLayers.get_u_scale(level);
    MultiFab* temp_scale_mf = FaceLayers.get_t_scale(level);
    MultiFab* qstar_field = FaceLayers.get_q_scale(level);
    MultiFab* mo_len_mf   = FaceLayers.get_mo_len(level);
    MultiFab* ref_height_mf   = FaceLayers.get_ref_height(level);
    const MultiFab* roughness_len_mf       = FaceLayers.get_rough(level);
    const MultiFab* mean_theta_mf     = FaceLayers.get_surface_mean(level, 3);
    iMultiFab* land_mask_mf         = FaceLayers.get_land_mask(level);
    const stability_funcs stab_fns = FaceLayers.stability_functions();
    const bool surf_moisture_on = moisture_active && (qstar_field != nullptr);

    const int nstep = want_tendencies ? mynn_advance_state_nwork : mynn_advance_state_k_only_nwork;
    const int nwork = amrex::max(amrex::max(nstep, mynn_setup_state_nwork), 2 + mynn_diffuse_scalar_nwork);
    const int side  = amrex::max(1, int(std::sqrt(Real(eddy_nut_arr.columns_per_chunk_max()))));

    MultiFab& state_store_mf  = eddy_nut_arr.state();
    MultiFab& column_status_mf = eddy_nut_arr.columns();
    MultiFab* diagnostic_fields_mf   = eddy_nut_arr.diagnostics();
    MultiFab& vert_exchange_mf   = eddy_nut_arr.vertical_mixing_coef();

    if (diagnostic_fields_mf && !want_tendencies) {
        diagnostic_fields_mf->setVal(Real(-999), DiagComp::uw, DiagComp::wqv - DiagComp::uw + 1);
    }

    if (eddy_nut_arr.verbose() > 0) {
        const Real col_total = Real(column_status_mf.boxArray().numPts());
        const Real ndone = column_status_mf.sum(ColumnSlot::initialized);
        if (ndone < col_total) {
            amrex::Print() << "MYNN-EDMF level " << level << ": initializing "
                           << static_cast<long>(col_total - ndone) << " of " << static_cast<long>(col_total)
                           << " columns" << std::endl;
        }
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(state_working, TileXYOnly()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(bx.smallEnd(2) == domain.smallEnd(2) &&
                                         bx.bigEnd(2)   == domain.bigEnd(2),
            "sim.pbl_scheme = TWOHALF_EDMF needs boxes (and tiles) that span the whole column");

        using ConstFieldView = Array4<Real const>;
        const ConstFieldView cons = state_working.const_array(mfi);
        const ConstFieldView uarr = xvel.const_array(mfi);
        const ConstFieldView varr = yvel.const_array(mfi);
        const ConstFieldView warr = has_vert_vel ? zvel->const_array(mfi) : ConstFieldView{};
        const Array4<Real> eddy_k_arr     = mixCoeffMf ? mixCoeffMf->array(mfi) : Array4<Real>{};
        const Array4<Real> q_cell_next   = want_tendencies ? cons_updated->array(mfi) : Array4<Real>{};
        const Array4<Real> du_cell_view     = want_tendencies ? du_cell_mf->array(mfi) : Array4<Real>{};
        const Array4<Real> dv_cell_view     = want_tendencies ? dv_cell_mf->array(mfi) : Array4<Real>{};
        const ConstFieldView z_node_heights = has_nodal_z ? z_phys_nd->const_array(mfi) : ConstFieldView{};
        const ConstFieldView rad_heat_view = use_topdown_heat ? heat_rate_mf->const_array(mfi) : ConstFieldView{};

        const ConstFieldView ustar = fric_vel_mf->const_array(mfi);
        const ConstFieldView temp_star = temp_scale_mf->const_array(mfi);
        const ConstFieldView moist_star = surf_moisture_on ? qstar_field->const_array(mfi) : ConstFieldView{};
        const ConstFieldView mo_len  = mo_len_mf->const_array(mfi);
        const ConstFieldView ref_height  = ref_height_mf->const_array(mfi);
        const ConstFieldView z0    = roughness_len_mf->const_array(mfi);
        const ConstFieldView thm   = mean_theta_mf->const_array(mfi);
        const Array4<int const> land_flag  = land_mask_mf ? land_mask_mf->const_array(mfi) : Array4<int const>{};

        const Array4<Real> st  = state_store_mf.array(mfi);
        const Array4<Real> col = column_status_mf.array(mfi);
        const Array4<Real> dg  = diagnostic_fields_mf ? diagnostic_fields_mf->array(mfi) : Array4<Real>{};
        const Array4<Real> kx  = vert_exchange_mf.array(mfi);
        const bool emit_diags = (diagnostic_fields_mf != nullptr);

        Box column_region = bx; column_region.setRange(2, klo);
        BoxList chunks(column_region);
        chunks.maxSize(IntVect(AMREX_D_DECL(side, side, 1)));

        for (const Box& cbx : chunks)
        {
            Box chunk_zface_box = cbx; chunk_zface_box.setRange(2, klo, nz + 1);
            Box cells = cbx; cells.setRange(2, klo, nz);

            FArrayBox input_fab(chunk_zface_box, InputSlots::NumComps, The_Async_Arena());
            FArrayBox ex_fab(chunk_zface_box, ExchangeSlots::NumComps, The_Async_Arena());
            FArrayBox tend_fab(chunk_zface_box, want_tendencies ? int(TendencySlots::NumComps) : 1, The_Async_Arena());
            FArrayBox work_fab(chunk_zface_box, nwork, The_Async_Arena());
            const Array4<Real> in = input_fab.array();
            const Array4<Real> ex = ex_fab.array();
            const Array4<Real> td = tend_fab.array();
            const Array4<Real> wk = work_fab.array();

            ParallelFor(cells, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const Real rho = cons(i,j,k,ConsDensity_comp);
                const Real qv  = (iqv >= 0) ? amrex::max(cons(i,j,k,iqv)/rho, Real(0)) : Real(0);
                const Real qc  = (iqc >= 0) ? amrex::max(cons(i,j,k,iqc)/rho, Real(0)) : Real(0);
                const Real qi  = (iqi >= 0) ? amrex::max(cons(i,j,k,iqi)/rho, Real(0)) : Real(0);
                const Real th  = cons(i,j,k,RhoPotTemp_comp)/rho;
                const Real p   = getPressureFromRhoTheta(cons(i,j,k,RhoPotTemp_comp), qv);
                const Real pressure_ratio_pow = std::pow(p/p_0, R_d/dry_spheat);

                Real dz = z_cell_spacing;
                if (has_nodal_z) {
                    dz = fourth*( (z_node_heights(i,j,k+1) + z_node_heights(i+1,j,k+1) + z_node_heights(i,j+1,k+1) + z_node_heights(i+1,j+1,k+1))
                                - (z_node_heights(i,j,k  ) + z_node_heights(i+1,j,k  ) + z_node_heights(i,j+1,k  ) + z_node_heights(i+1,j+1,k  )) );
                }

                in(i,j,k,InputSlots::dz)    = dz;
                in(i,j,k,InputSlots::u)     = half_value*(uarr(i,j,k) + uarr(i+1,j,k));
                in(i,j,k,InputSlots::v)     = half_value*(varr(i,j,k) + varr(i,j+1,k));
                in(i,j,k,InputSlots::w)     = has_vert_vel ? half_value*(warr(i,j,k) + warr(i,j,k+1)) : Real(0);
                in(i,j,k,InputSlots::th)    = th;
                in(i,j,k,InputSlots::tk)    = th*pressure_ratio_pow;
                in(i,j,k,InputSlots::p)     = p;
                in(i,j,k,InputSlots::pressure_ratio_pow) = pressure_ratio_pow;
                in(i,j,k,InputSlots::rho)   = rho;
                in(i,j,k,InputSlots::sqv)   = qv/(one + qv);
                in(i,j,k,InputSlots::sqc)   = qc/(one + qv);
                in(i,j,k,InputSlots::sqi)   = qi/(one + qv);
                in(i,j,k,InputSlots::qke)   = amrex::max(two*cons(i,j,k,RhoTurbEnergy_comp)/rho, Real(closure::turb_energy_floor));
                in(i,j,k,InputSlots::qnc)   = (inc >= 0) ? amrex::max(cons(i,j,k,inc)/rho, Real(0)) : Real(0);
                in(i,j,k,InputSlots::qni)   = (ini >= 0) ? amrex::max(cons(i,j,k,ini)/rho, Real(0)) : Real(0);
                in(i,j,k,InputSlots::rad_heating) = use_topdown_heat ? rad_heat_view(i,j,k,0) + rad_heat_view(i,j,k,1) : Real(0);
            });

            ParallelFor(cbx, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                auto icol = [&](int n) { return PblEddyMfColumn{&in(i,j,klo,n), in.get_stride<2>()}; };
                auto sigma_entries = [&](int n) { return PblEddyMfColumn{&st(i,j,klo,n), st.get_stride<2>()}; };
                auto exch_column = [&](int n) { return PblEddyMfColumn{&ex(i,j,klo,n), ex.get_stride<2>()}; };
                auto tcol = [&](int n) { return PblEddyMfColumn{&td(i,j,klo,n), td.get_stride<2>()}; };

                MYNNInputProfiles cin;
                cin.dz  = icol(InputSlots::dz);  cin.u     = icol(InputSlots::u);     cin.v   = icol(InputSlots::v);
                cin.w   = icol(InputSlots::w);   cin.th    = icol(InputSlots::th);    cin.tk  = icol(InputSlots::tk);
                cin.p   = icol(InputSlots::p);   cin.pressure_ratio_pow = icol(InputSlots::pressure_ratio_pow); cin.rho = icol(InputSlots::rho);
                cin.sqv = icol(InputSlots::sqv); cin.sqc   = icol(InputSlots::sqc);   cin.sqi = icol(InputSlots::sqi);
                cin.qnc = icol(InputSlots::qnc); cin.qni   = icol(InputSlots::qni);
                if (use_topdown_heat) { cin.rad_heating = icol(InputSlots::rad_heating); }

                const Real rho0  = cin.rho(0);
                const Real us    = ustar(i,j,0);
                const Real flt   = -us*temp_star(i,j,0);
                const Real flq   = surf_moisture_on ? -us*moist_star(i,j,0) : Real(0);
                const Real qv1   = cin.sqv(0)/(one - cin.sqv(0));
                const Real cpm   = c.cp*(one + Real(0.84)*qv1);

                const Real L     = mo_len(i,j,0);
                const Real zr    = ref_height(i,j,0);
                const Real zeta  = (std::abs(L) < Real(1.e30)) ? zr/L : Real(0);
                const Real th_sfc_val  = thm(i,j,0) - temp_star(i,j,0)/VON_KARMAN
                                 * (std::log(zr/z0(i,j,0)) - stab_fns.calc_heat_psi(zeta));

                cin.dx    = horiz_cell_size;
                cin.land_water_flag = (land_flag && land_flag(i,j,0) == 0) ? Real(2) : Real(1);
                cin.ust   = us;
                cin.hfx   = flt*rho0*cpm;
                cin.qfx   = flq*rho0;
                cin.ts    = th_sfc_val*cin.pressure_ratio_pow(0);
                cin.ps    = cin.p(0) + rho0*c.gravitational_accel*half_value*cin.dz(0);
                cin.wind_spd_val  = amrex::max(std::sqrt(cin.u(0)*cin.u(0) + cin.v(0)*cin.v(0)), Real(0.1));

                MYNNStateFields cst;
                cst.qke = icol(InputSlots::qke);

                cst.el = sigma_entries(StateSlot::el); cst.sh = sigma_entries(StateSlot::sh); cst.sm = sigma_entries(StateSlot::sm);
                cst.tsq = sigma_entries(StateSlot::tsq); cst.qsq = sigma_entries(StateSlot::qsq); cst.cov = sigma_entries(StateSlot::cov);
                cst.bl_cloud_qc = sigma_entries(StateSlot::bl_cloud_qc); cst.bl_cloud_qi = sigma_entries(StateSlot::bl_cloud_qi);
                cst.pbl_cloud_fraction = sigma_entries(StateSlot::pbl_cloud_fraction);

                cst.bl_height = col(i,j,0,ColumnSlot::bl_height);
                cst.k_bltop = int(col(i,j,0,ColumnSlot::k_bltop));
                cst.inv_obuk = (std::abs(L) < Real(1.e30)) ? one/L : Real(0);

                MYNNOutputProfiles out;
                out.diff_mom = exch_column(ExchangeSlots::m); out.diff_heat = exch_column(ExchangeSlots::h); out.diff_moist = exch_column(ExchangeSlots::q);
                if (want_tendencies) {
                    out.du  = tcol(TendencySlots::du);  out.dv  = tcol(TendencySlots::dv);
                    out.dth = tcol(TendencySlots::dth); out.dqv = tcol(TendencySlots::dqv);
                    out.dqc = tcol(TendencySlots::dqc); out.dqi = tcol(TendencySlots::dqi);
                    out.dq_cloud_number = tcol(TendencySlots::dq_cloud_number); out.dq_ice_number = tcol(TendencySlots::dq_ice_number);
                }
                if (emit_diags && want_tendencies) {
                    out.uw   = PblEddyMfColumn{&dg(i,j,klo,DiagComp::uw),   dg.get_stride<2>()};
                    out.vw   = PblEddyMfColumn{&dg(i,j,klo,DiagComp::vw),   dg.get_stride<2>()};
                    out.vert_flux_thl = PblEddyMfColumn{&dg(i,j,klo,DiagComp::vert_flux_thl), dg.get_stride<2>()};
                    out.wqv  = PblEddyMfColumn{&dg(i,j,klo,DiagComp::wqv),  dg.get_stride<2>()};
                }
                if (emit_diags) {
                    out.updraft_frac   = PblEddyMfColumn{&dg(i,j,klo,DiagComp::updraft_frac),   dg.get_stride<2>()};
                    out.updraft_w   = PblEddyMfColumn{&dg(i,j,klo,DiagComp::updraft_w),   dg.get_stride<2>()};
                    out.massflux_qt  = PblEddyMfColumn{&dg(i,j,klo,DiagComp::massflux_qt),  dg.get_stride<2>()};
                    out.massflux_thl = PblEddyMfColumn{&dg(i,j,klo,DiagComp::massflux_thl), dg.get_stride<2>()};
                    out.massflux_qc  = PblEddyMfColumn{&dg(i,j,klo,DiagComp::massflux_qc),  dg.get_stride<2>()};
                }

                PblEddyMfWorkspace ws;
                ws.base = &wk(i,j,klo,0); ws.kstride = wk.get_stride<2>(); ws.column_stride = wk.get_stride<3>();
                ws.nz = nz; ws.col_total = nwork;

                if (col(i,j,0,ColumnSlot::initialized) == Real(0)) {
                    mynn_setup_state(nz, cin, cst, opt, flag.qi, false, ws, c);
                    col(i,j,0,ColumnSlot::initialized) = Real(1);
                }
                mynn_advance_state(nz, dt, cin, cst, out, flag, opt, want_tendencies, ws, c);

                const auto exm = exch_column(ExchangeSlots::m), exh = exch_column(ExchangeSlots::h), exq = exch_column(ExchangeSlots::q);
                for (int kk = 0; kk < nz; ++kk) {
                    Real km, kh, kq;
                    if (kk == 0) {
                        km = exm(1); kh = exh(1); kq = exq(1);
                    } else if (kk == nz-1) {
                        km = exm(nz-1); kh = exh(nz-1); kq = exq(nz-1);
                    } else {
                        km = half_value*(exm(kk) + exm(kk+1));
                        kh = half_value*(exh(kk) + exh(kk+1));
                        kq = half_value*(exq(kk) + exq(kk+1));
                    }
                    const int k = klo + kk;
                    const Real rho = cin.rho(kk);
                    if (eddy_k_arr) {
                        eddy_k_arr(i,j,k,EddyCoeffIds::Viscosity_v)   = rho*km;
                        eddy_k_arr(i,j,k,EddyCoeffIds::PotTemp_v) = rho*kh;
                        eddy_k_arr(i,j,k,EddyCoeffIds::Q_v)     = rho*kh;
                        eddy_k_arr(i,j,k,EddyCoeffIds::Tracer_v) = rho*kh;
                        eddy_k_arr(i,j,k,EddyCoeffIds::TurbEnergy_v)    = rho*closure::ke_diff_factor*kq;
                        eddy_k_arr(i,j,k,EddyCoeffIds::MixingLength) =
                            (kk < nz-1) ? half_value*(cst.el(kk) + cst.el(kk+1)) : cst.el(kk);
                    }
                    kx(i,j,k,0) = rho*km;
                    kx(i,j,k,1) = rho*kh;
                    if (emit_diags) {
                        dg(i,j,k,DiagComp::diff_mom) = km;
                        dg(i,j,k,DiagComp::diff_heat) = kh;
                    }
                    if (want_tendencies) {
                        const Real mix_ratio_factor = one/(one - cin.sqv(kk));
                        q_cell_next(i,j,k,RhoPotTemp_comp) += rho*dt*out.dth(kk);
                        if (iqv >= 0) {
                            q_cell_next(i,j,k,iqv) = amrex::max(q_cell_next(i,j,k,iqv) + rho*dt*out.dqv(kk)*mix_ratio_factor, Real(0));
                        }
                        if (condensate_mix_on && iqc >= 0) {
                            q_cell_next(i,j,k,iqc) = amrex::max(q_cell_next(i,j,k,iqc) + rho*dt*out.dqc(kk)*mix_ratio_factor, Real(0));
                        }
                        if (condensate_mix_on && iqi >= 0) {
                            q_cell_next(i,j,k,iqi) = amrex::max(q_cell_next(i,j,k,iqi) + rho*dt*out.dqi(kk)*mix_ratio_factor, Real(0));
                        }
                        if (number_mix_on && inc >= 0) {
                            q_cell_next(i,j,k,inc) = amrex::max(q_cell_next(i,j,k,inc) + rho*dt*out.dq_cloud_number(kk), Real(0));
                        }
                        if (number_mix_on && ini >= 0) {
                            q_cell_next(i,j,k,ini) = amrex::max(q_cell_next(i,j,k,ini) + rho*dt*out.dq_ice_number(kk), Real(0));
                        }
                        q_cell_next(i,j,k,RhoTurbEnergy_comp) = rho*half_value*cst.qke(kk);
                        du_cell_view(i,j,k) = out.du(kk);
                        dv_cell_view(i,j,k) = out.dv(kk);
                    }
                }

                for (int n = 0; n < tracer_count; ++n) {
                    const int comp = tracer_index_list[n];
                    PblEddyMfWorkspaceScope tracer_scope(ws);
                    PblEddyMfColumn phi  = ws.get();
                    PblEddyMfColumn dphi = ws.get();
                    for (int kk = 0; kk < nz; ++kk) { phi(kk) = q_cell_next(i,j,klo+kk,comp)/cin.rho(kk); }
                    mynn_diffuse_scalar(nz, dt, cin.dz, cin.rho, exh, phi, dphi, ws);
                    for (int kk = 0; kk < nz; ++kk) {
                        q_cell_next(i,j,klo+kk,comp) += cin.rho(kk)*dt*dphi(kk);
                    }
                }

                col(i,j,0,ColumnSlot::bl_height)     = cst.bl_height;
                col(i,j,0,ColumnSlot::k_bltop)     = Real(cst.k_bltop);
                col(i,j,0,ColumnSlot::inv_obuk)     = cst.inv_obuk;
                col(i,j,0,ColumnSlot::max_mass_flux)    = out.max_mass_flux;
                col(i,j,0,ColumnSlot::top_idx)     = Real(out.top_idx);
                col(i,j,0,ColumnSlot::ztop_val)     = out.ztop_val;
                col(i,j,0,ColumnSlot::max_plume_width) = out.max_plume_width;
            });
        }
    }

    if (FaceLayers.layer_height_mode == SurfaceBoundary::BLHeightMethod::TWOHALF_EDMF) {
        FaceLayers.set_bl_height(level, column_status_mf);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int clamped_face_index (int i, int lo, int hi, bool periodic) noexcept
{
    return periodic ? i : amrex::min(amrex::max(i, lo), hi);
}

}

void
ComputeDiffusivityTkeMassFlux (Real dt,
                            const MultiFab& xvel,
                            const MultiFab& yvel,
                            const MultiFab& state_working,
                            MultiFab& mixCoeffMf,
                            const Geometry& geom,
                            const TurbulenceConfig& turbSettings,
                            std::unique_ptr<SurfaceBoundary>& FaceLayers,
                            bool  ,
                            bool moisture_active,
                            int level,
                            const BCRec*  ,
                            bool  ,
                            const std::unique_ptr<MultiFab>& z_phys_nd,
                            const std::unique_ptr<MultiFab>&  ,
                            const std::unique_ptr<MultiFab>&  ,
                            const MoistureSlots& humid_indices,
                            const MultiFab* heat_rate_mf,
                            PblStateStore* eddy_nut_arr)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(eddy_nut_arr != nullptr,
        "sim.pbl_scheme = TWOHALF_EDMF needs the per-level MYNN-EDMF state");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(FaceLayers != nullptr,
        "sim.pbl_scheme = TWOHALF_EDMF needs zlo.type = sfc_layer");

    if (turbSettings.mynnedmf_as_tendency) {
        const bool state_layout_ok = eddy_nut_arr->initialized() &&
                                eddy_nut_arr->state().boxArray() == mixCoeffMf.boxArray() &&
                                eddy_nut_arr->state().DistributionMap() == mixCoeffMf.DistributionMap();
        const int khi = state_working.boxArray().minimalBox().bigEnd(2);
        for (MFIter mfi(mixCoeffMf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.tilebox();
            const Array4<Real> eddy_k_arr = mixCoeffMf.array(mfi);
            const Array4<Real const> st = state_layout_ok ? eddy_nut_arr->state().const_array(mfi) : Array4<Real const>{};
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                eddy_k_arr(i,j,k,EddyCoeffIds::Viscosity_v)   = Real(0);
                eddy_k_arr(i,j,k,EddyCoeffIds::PotTemp_v) = Real(0);
                eddy_k_arr(i,j,k,EddyCoeffIds::Q_v)     = Real(0);
                eddy_k_arr(i,j,k,EddyCoeffIds::TurbEnergy_v)    = Real(0);
                eddy_k_arr(i,j,k,EddyCoeffIds::Tracer_v) = Real(0);
                eddy_k_arr(i,j,k,EddyCoeffIds::MixingLength) = !st ? Real(0) :
                    (k < khi) ? half_value*(st(i,j,k,StateSlot::el) + st(i,j,k+1,StateSlot::el))
                              : st(i,j,k,StateSlot::el);
            });
        }
        return;
    }

    process_columns(dt, xvel, yvel, nullptr, state_working, &mixCoeffMf, nullptr, nullptr, nullptr,
                geom, *FaceLayers, moisture_active, level, z_phys_nd.get(), humid_indices,
                heat_rate_mf, *eddy_nut_arr);
}

void
ApplyMYNNEDMFSources (Real dt,
                         MultiFab& cons,
                         MultiFab& xvel,
                         MultiFab& yvel,
                         const MultiFab& zvel,
                         const Geometry& geom,
                         SurfaceBoundary& FaceLayers,
                         bool moisture_active,
                         int level,
                         const MultiFab* z_phys_nd,
                         const MoistureSlots& humid_indices,
                         const MultiFab* heat_rate_mf,
                         PblStateStore& eddy_nut_arr)
{
    BL_PROFILE("ApplyMYNNEDMFSources()");

    MultiFab du_cell_mf(cons.boxArray(), cons.DistributionMap(), 1, 1);
    MultiFab dv_cell_mf(cons.boxArray(), cons.DistributionMap(), 1, 1);
    du_cell_mf.setVal(0.0);
    dv_cell_mf.setVal(0.0);

    process_columns(dt, xvel, yvel, &zvel, cons, nullptr, &cons, &du_cell_mf, &dv_cell_mf,
                geom, FaceLayers, moisture_active, level, z_phys_nd, humid_indices,
                heat_rate_mf, eddy_nut_arr);

    du_cell_mf.FillBoundary(geom.periodicity());
    dv_cell_mf.FillBoundary(geom.periodicity());

    const Box& dom = geom.Domain();
    const int ilo = dom.smallEnd(0), ihi = dom.bigEnd(0);
    const int jlo = dom.smallEnd(1), jhi = dom.bigEnd(1);
    const bool level_wraps_x = geom.isPeriodic(0), level_wraps_y = geom.isPeriodic(1);

    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box xbx = mfi.nodaltilebox(0);
        const Box ybx = mfi.nodaltilebox(1);
        const Array4<Real const> du = du_cell_mf.const_array(mfi);
        const Array4<Real const> dv = dv_cell_mf.const_array(mfi);
        const Array4<Real> u = xvel.array(mfi);
        const Array4<Real> v = yvel.array(mfi);
        ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int il = clamped_face_index(i-1, ilo, ihi, level_wraps_x);
            const int ir = clamped_face_index(i,   ilo, ihi, level_wraps_x);
            u(i,j,k) += dt*half_value*(du(il,j,k) + du(ir,j,k));
        });
        ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int jb = clamped_face_index(j-1, jlo, jhi, level_wraps_y);
            const int jt = clamped_face_index(j,   jlo, jhi, level_wraps_y);
            v(i,j,k) += dt*half_value*(dv(i,jb,k) + dv(i,jt,k));
        });
    }
    xvel.OverrideSync(geom.periodicity());
    yvel.OverrideSync(geom.periodicity());
}
