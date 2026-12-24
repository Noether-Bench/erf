#include "ATMSIM_ShocDriver.H"
#include "ATMSIM_ShocDiffusionSolver.H"

#include "AtmSim_IndexMap.H"
#include "AtmSim_LengthScaleCellSize.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_Gpu.H>

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

using namespace amrex;

bool
closure_boxarray_spans_full_height (const BoxArray& ba, const Box& domain)
{
    const int domain_vert_lo = domain.smallEnd(2);
    const int domain_k_hi = domain.bigEnd(2);
    for (int ibox = 0; ibox < ba.size(); ++ibox) {
        const Box& bx = ba[ibox];
        if (bx.smallEnd(2) != domain_vert_lo || bx.bigEnd(2) != domain_k_hi) {
            return false;
        }
    }
    return true;
}

namespace atmsim_detail_ShocDriver {
    constexpr int k_shoc_vert_eddy_comp = EddyCoeffIds::Viscosity_v;
    constexpr int k_shoc_vert_eddy_count = EddyCoeffIds::Q_v - EddyCoeffIds::Viscosity_v + 1;

    struct ShocColumnFaultRecord
    {
        amrex::Real fault_score = 0.0_rt;
        std::string reason;
        int fab_index = -1;
        int i = -1;
        int j = -1;
        int k = -1;
        int kk = -1;
        int ic = -1;
    };

    template <typename Fab>
    FArrayBox
    stage_fab_on_host (const Fab& src)
    {
#ifdef AMREX_USE_GPU
        FArrayBox dst(src.box(), src.nComp(), amrex::The_Pinned_Arena());
        const std::size_t nbytes = static_cast<std::size_t>(dst.size()) * sizeof(Real);
        if (src.arena()->isManaged() || src.arena()->isDevice()) {
            static bool gpu_path_logged = false;
            if (!gpu_path_logged) {
                amrex::Print() << "NATIVE_SHOC_DEBUG_COPY_HELPER_GPU_PATH\n";
                gpu_path_logged = true;
            }
            amrex::Gpu::dtoh_memcpy_async(dst.dataPtr(), src.dataPtr(), nbytes);
            amrex::Gpu::streamSynchronize();
        } else {
            std::memcpy(dst.dataPtr(), src.dataPtr(), nbytes);
        }
        return dst;
#else
        FArrayBox dst(src.box(), src.nComp());
        dst.template copy<RunOn::Host>(src);
        return dst;
#endif
    }

    void log_shoc_debug_settings_once (const ShocRunSettings& opts)
    {
        static bool printed = false;
        if (printed) {
            return;
        }
        printed = true;

        std::ostringstream os;
        os << std::boolalpha;
        os << "LEGACY_CLOSURE_PBL debug thresholds:\n"
           << "  pot_temp_tendency=" << opts.debug_faulty_column_theta_tend_limit << "\n"
           << "  q_tend=" << opts.debug_faulty_column_q_tend_limit << "\n"
           << "  stability_freq=" << opts.debug_faulty_column_buoy_freq_limit << "\n"
           << "  min_dz=" << opts.debug_faulty_column_min_dz << "\n"
           << "  scalar_moment=" << opts.debug_faulty_column_scalar_moment_limit << "\n"
           << "LEGACY_CLOSURE_PBL debug switches:\n"
           << "  debug_faulty_column=" << opts.debug_faulty_column << "\n"
           << "  debug_faulty_column_abort=" << opts.debug_faulty_column_abort << "\n"
           << "  debug_skip_pdf_cloud_increment=" << opts.debug_skip_pdf_cloud_increment << "\n"
           << "  debug_skip_theta_state_update=" << opts.debug_skip_theta_state_update << "\n"
           << "  debug_skip_moisture_state_update=" << opts.debug_skip_moisture_state_update << "\n"
           << "  debug_skip_tke_state_update=" << opts.debug_skip_tke_state_update << "\n";
        amrex::Print() << os.str();
    }

    void notify_shoc_debug_overrides_once (const ShocRunSettings& opts)
    {
        static bool warning_printed = false;
        if (warning_printed) {
            return;
        }
        if (!opts.debug_skip_pdf_cloud_increment &&
            !opts.debug_skip_theta_state_update &&
            !opts.debug_skip_moisture_state_update &&
            !opts.debug_skip_tke_state_update) {
            return;
        }
        warning_printed = true;

        std::ostringstream os;
        os << std::boolalpha;
        os << "WARNING: native LEGACY_CLOSURE_PBL debug override active:\n"
           << "  debug_skip_pdf_cloud_increment = " << opts.debug_skip_pdf_cloud_increment << "\n"
           << "  debug_skip_theta_state_update = " << opts.debug_skip_theta_state_update << "\n"
           << "  debug_skip_moisture_state_update = " << opts.debug_skip_moisture_state_update << "\n"
           << "  debug_skip_tke_state_update = " << opts.debug_skip_tke_state_update << "\n"
           << "These options are for debugging only and change native LEGACY_CLOSURE_PBL numerics.\n";
        amrex::Print() << os.str();
    }

    void demand_full_height_shoc_boxes (const BoxArray& ba, const Box& domain)
    {
        if (!closure_boxarray_spans_full_height(ba, domain)) {
            amrex::Abort(
                "Native LEGACY_CLOSURE_PBL requires each BoxArray box on a LEGACY_CLOSURE_PBL-active level to span the full vertical domain. Z-split boxes are not supported. Increase the vertical max_grid_size/blocking size, or use full-column refined grids.");
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real interp_linear_at (Real x0, Real x1, Real y0, Real y1, Real x)
    {
        const Real denom = x1 - x0;
        if (amrex::Math::abs(denom) <= 1.0e-12_rt) {
            return 0.5_rt * (y0 + y1);
        }
        return y0 + (y1 - y0) * (x - x0) / denom;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int neighbor_index_clamped (int idx, int domlo, int domhi, bool periodic)
    {
        return periodic ? idx : clamp_range(idx, domlo, domhi);
    }

    void seed_retained_turbulence_impl (
        Box const& plane_box,
        ShocColumnGrid layout,
        Array4<const Real> const& density_host,
        Array4<const Real> const& carried,
        Array4<const Real> const& host_diffusivity,
        Array4<Real> const& tk,
        Array4<Real> const& tkh,
        bool retained_turb_valid)
    {
        ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            const int ic = closure_column_index(layout, i, j);
            for (int kk = 0; kk < layout.nlev; ++kk) {
                const int k = layout.kmin + kk;
                if (retained_turb_valid && carried(i,j,k,2) > 0.5_rt) {
                    tk(ic,kk,0) = carried(i,j,k,0);
                    tkh(ic,kk,0) = carried(i,j,k,1);
                } else {
                    const Real rho = amrex::max(density_host(i,j,k,ConsDensity_comp), 1.0e-12_rt);
                    tk(ic,kk,0) = amrex::max(0.0_rt, host_diffusivity(i,j,k,EddyCoeffIds::Viscosity_v) / rho);
                    tkh(ic,kk,0) = amrex::max(0.0_rt, host_diffusivity(i,j,k,EddyCoeffIds::PotTemp_v) / rho);
                }
            }
        });
    }

    void store_retained_turbulence_impl (
        Box const& plane_box,
        ShocColumnGrid layout,
        Array4<Real> const& carried,
        Array4<const Real> const& tk,
        Array4<const Real> const& tkh)
    {
        ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            const int ic = closure_column_index(layout, i, j);
            for (int kk = 0; kk < layout.nlev; ++kk) {
                const int k = layout.kmin + kk;
                carried(i,j,k,0) = tk(ic,kk,0);
                carried(i,j,k,1) = tkh(ic,kk,0);
                carried(i,j,k,2) = 1.0_rt;
            }
        });
    }

    void seed_retained_buoyancy_flux_impl (
        Box const& plane_box,
        ShocColumnGrid layout,
        Array4<const Real> const& retained_turb,
        Array4<const Real> const& carried,
        Array4<Real> const& w_virt_pot_temp_moment)
    {
        ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            const int ic = closure_column_index(layout, i, j);
            for (int kk = 0; kk < layout.nlev; ++kk) {
                const int k = layout.kmin + kk;
                if (retained_turb(i,j,k,2) > 0.5_rt) {
                    w_virt_pot_temp_moment(ic,kk,0) = carried(i,j,k,0);
                }
            }
        });
    }

    void store_retained_buoyancy_flux_impl (
        Box const& plane_box,
        ShocColumnGrid layout,
        Array4<Real> const& carried,
        Array4<const Real> const& w_virt_pot_temp_moment)
    {
        ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
        {
            const int ic = closure_column_index(layout, i, j);
            for (int kk = 0; kk < layout.nlev; ++kk) {
                const int k = layout.kmin + kk;
                carried(i,j,k,0) = w_virt_pot_temp_moment(ic,kk,0);
            }
        });
    }

    void apply_periodic_face_impl (MultiFab& mf, const Geometry& geom)
    {
        mf.OverrideSync(geom.periodicity());
    }

    void add_conserved_tendencies_impl (MultiFab& cons,
                                       const MultiFab& pot_temp_tendency_cc,
                                       const MultiFab& vapor_tendency_cc,
                                       const MultiFab& cloud_water_tendency_cc,
                                       const MultiFab& cloud_ice_tendency_cc,
                                       const MultiFab& tkin_tendency_cc,
                                       int vap_comp_index,
                                       int cloud_water_comp,
                                       int ice_idx_slot,
                                       const ShocRunSettings& opts,
                                       double implicit_timestep)
    {
        Real dt = static_cast<Real>(implicit_timestep);

        const bool has_vapor_comp = closure_valid_comp(vap_comp_index, cons.nComp());
        const bool has_cloud_component = closure_valid_comp(cloud_water_comp, cons.nComp());
        const bool has_cloud_ice = closure_valid_comp(ice_idx_slot, cons.nComp());

        for (MFIter mfi(cons, false); mfi.isValid(); ++mfi) {
            const auto rho = cons.const_array(mfi);
            auto cc = cons.array(mfi);
            const auto pot_temp_tendency = pot_temp_tendency_cc.const_array(mfi);
            const auto vapor_tendency = vapor_tendency_cc.const_array(mfi);
            const auto cloud_water_tendency = cloud_water_tendency_cc.const_array(mfi);
            const auto cloud_ice_tendency = cloud_ice_tendency_cc.const_array(mfi);
            const auto tkin_tendency = tkin_tendency_cc.const_array(mfi);

            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const Real density_bc_val = rho(i,j,k,ConsDensity_comp);
                if (!opts.debug_skip_theta_state_update) {
                    cc(i,j,k,RhoPotTemp_comp) += density_bc_val * dt * pot_temp_tendency(i,j,k);
                }
                if (!opts.debug_skip_moisture_state_update) {
                    if (has_vapor_comp) {
                        cc(i,j,k,vap_comp_index) = amrex::max(
                            cc(i,j,k,vap_comp_index) + density_bc_val * dt * vapor_tendency(i,j,k), Real(0.));
                    }
                    if (has_cloud_component) {
                        cc(i,j,k,cloud_water_comp) = amrex::max(
                            cc(i,j,k,cloud_water_comp) + density_bc_val * dt * cloud_water_tendency(i,j,k), Real(0.));
                    }
                    if (has_cloud_ice) {
                        cc(i,j,k,ice_idx_slot) = amrex::max(
                            cc(i,j,k,ice_idx_slot) + density_bc_val * dt * cloud_ice_tendency(i,j,k), Real(0.));
                    }
                }
                if (!opts.debug_skip_tke_state_update) {
                    cc(i,j,k,RhoTurbEnergy_comp) = amrex::max(
                        cc(i,j,k,RhoTurbEnergy_comp) + density_bc_val * dt * tkin_tendency(i,j,k), Real(0.));
                }
            });
        }
    }

    void add_face_velocity_tendency_impl (MultiFab& vel,
                                                const MultiFab& vel_tendency,
                                                double implicit_timestep)
    {
        Real dt = static_cast<Real>(implicit_timestep);
        for (MFIter mfi(vel_tendency, false); mfi.isValid(); ++mfi) {
            auto v = vel.array(mfi);
            const auto tend = vel_tendency.const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                v(i,j,k) += dt * tend(i,j,k);
            });
        }
    }
}
using namespace atmsim_detail_ShocDriver;

ClosureDriver::ClosureDriver (int lev, const SolverSettings& solver_config)
    : m_lev(lev),
      m_moisture_comp_ids(solver_config.humid_indices)
{
    m_run_options.subgrid_transport_mode     = solver_config.tke_transport_mode;
    m_run_options.subgrid_momentum_mode = solver_config.tke_momentum_transport;

    load_shoc_runtime_settings(m_run_options);
    check_shoc_runtime_settings(m_run_options);
    notify_shoc_debug_overrides_once(m_run_options);
}

void
ClosureDriver::allocate_if_needed (const MultiFab& cons,
                            const MultiFab& xvel,
                            const MultiFab& yvel,
                            const MultiFab& turb_diffusivity)
{
    const bool buffers_changed =
        !m_theta_forcing_cc.isDefined() ||
        !m_u_forcing_fc.isDefined() ||
        !m_v_forcing_fc.isDefined() ||
        !m_mixing_coeffs_cc.isDefined() ||
        m_theta_forcing_cc.boxArray() != cons.boxArray() ||
        m_theta_forcing_cc.DistributionMap() != cons.DistributionMap() ||
        m_u_forcing_fc.boxArray() != xvel.boxArray() ||
        m_u_forcing_fc.DistributionMap() != xvel.DistributionMap() ||
        m_v_forcing_fc.boxArray() != yvel.boxArray() ||
        m_v_forcing_fc.DistributionMap() != yvel.DistributionMap() ||
        m_mixing_coeffs_cc.boxArray() != turb_diffusivity.boxArray() ||
        m_mixing_coeffs_cc.DistributionMap() != turb_diffusivity.DistributionMap();

    const bool retained_layout_changed =
        !m_retained_turb_cc.isDefined() ||
        m_retained_turb_cc.boxArray() != cons.boxArray() ||
        m_retained_turb_cc.DistributionMap() != cons.DistributionMap();

    if (retained_layout_changed) {
        m_retained_turb_valid = false;
        m_retained_turb_cc.define(cons.boxArray(), cons.DistributionMap(), 3, 0);
        m_retained_wthv_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_retained_turb_cc.setVal(0.0);
        m_retained_wthv_moment_cc.setVal(0.0);
    }

    if (buffers_changed) {
        m_column_scratch_pool.clear();
        m_theta_forcing_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_qv_forcing_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_qc_forcing_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_qi_forcing_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_tke_forcing_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_u_forcing_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 1);
        m_v_forcing_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 1);
        m_u_forcing_fc.define(xvel.boxArray(), xvel.DistributionMap(), 1, 0);
        m_v_forcing_fc.define(yvel.boxArray(), yvel.DistributionMap(), 1, 0);
        m_mixing_coeffs_cc.define(turb_diffusivity.boxArray(), turb_diffusivity.DistributionMap(),
                                EddyCoeffIds::NumEddyCoeffs, 0);
        m_mcoef_sensible_flux_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_mcoef_latent_flux_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_pbl_height_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_friction_vel_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_mo_len_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_cloud_cover_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_cloud_liquid_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_ql_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_condensate_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_w_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_wqls_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_wthv_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_thl_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_qw_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_qwthl_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_wthl_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_wqw_moment_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_w_third_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_buoyancy_freq_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_turb_isotropy_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_tke_shear_source_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_tke_buoyancy_source_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
        m_tke_dissipation_cc.define(cons.boxArray(), cons.DistributionMap(), 1, 0);
    }
    m_theta_forcing_cc.setVal(0.0);
    m_qv_forcing_cc.setVal(0.0);
    m_qc_forcing_cc.setVal(0.0);
    m_qi_forcing_cc.setVal(0.0);
    m_tke_forcing_cc.setVal(0.0);
    m_u_forcing_cc.setVal(0.0);
    m_v_forcing_cc.setVal(0.0);
    m_u_forcing_fc.setVal(0.0);
    m_v_forcing_fc.setVal(0.0);
    m_mixing_coeffs_cc.setVal(0.0);
    m_mcoef_sensible_flux_cc.setVal(0.0);
    m_mcoef_latent_flux_cc.setVal(0.0);
    m_pbl_height_cc.setVal(0.0);
    m_friction_vel_cc.setVal(0.0);
    m_mo_len_cc.setVal(0.0);
    m_cloud_cover_cc.setVal(0.0);
    m_cloud_liquid_cc.setVal(0.0);
    m_ql_moment_cc.setVal(0.0);
    m_condensate_cc.setVal(0.0);
    m_w_moment_cc.setVal(0.0);
    m_wqls_moment_cc.setVal(0.0);
    m_wthv_moment_cc.setVal(0.0);
    m_thl_moment_cc.setVal(0.0);
    m_qw_moment_cc.setVal(0.0);
    m_qwthl_moment_cc.setVal(0.0);
    m_wthl_moment_cc.setVal(0.0);
    m_wqw_moment_cc.setVal(0.0);
    m_w_third_cc.setVal(0.0);
    m_buoyancy_freq_cc.setVal(0.0);
    m_turb_isotropy_cc.setVal(0.0);
    m_tke_shear_source_cc.setVal(0.0);
    m_tke_buoyancy_source_cc.setVal(0.0);
    m_tke_dissipation_cc.setVal(0.0);
}

void
ClosureDriver::seed_retained_turbulence (ShocColumnFields& col,
                                     const MFIter& mfi,
                                     const MultiFab& cons,
                                     const MultiFab& turb_diffusivity) const
{
    const auto density_host = cons.const_array(mfi);
    const auto carried = m_retained_turb_cc.const_array(mfi);
    const auto host_diffusivity = turb_diffusivity.const_array(mfi);
    auto tk = col.tk.array();
    auto tkh = col.tkh.array();
    const bool retained_turb_valid = m_retained_turb_valid;
    const auto layout = col.layout;
    const Box plane_box = amrex::makeSlab(mfi.validbox(), 2, layout.kmin);

    seed_retained_turbulence_impl(plane_box, layout, density_host, carried, host_diffusivity,
                                 tk, tkh, retained_turb_valid);
}

void
ClosureDriver::store_retained_turbulence (const ShocColumnFields& col,
                                      const MFIter& mfi)
{
    auto carried = m_retained_turb_cc.array(mfi);
    const auto tk = col.tk.const_array();
    const auto tkh = col.tkh.const_array();
    const auto layout = col.layout;
    const Box plane_box = amrex::makeSlab(mfi.validbox(), 2, layout.kmin);

    store_retained_turbulence_impl(plane_box, layout, carried, tk, tkh);
}

void
ClosureDriver::seed_retained_buoyancy_flux (ShocColumnFields& col,
                                        const MFIter& mfi) const
{
    if (!m_retained_turb_valid) {
        return;
    }

    const auto retained_turb = m_retained_turb_cc.const_array(mfi);
    const auto carried = m_retained_wthv_moment_cc.const_array(mfi);
    auto w_virt_pot_temp_moment = col.w_virt_pot_temp_moment.array();
    const auto layout = col.layout;
    const Box plane_box = amrex::makeSlab(mfi.validbox(), 2, layout.kmin);

    seed_retained_buoyancy_flux_impl(plane_box, layout, retained_turb, carried, w_virt_pot_temp_moment);
}

void
ClosureDriver::store_retained_buoyancy_flux (const ShocColumnFields& col,
                                         const MFIter& mfi)
{
    auto carried = m_retained_wthv_moment_cc.array(mfi);
    const auto w_virt_pot_temp_moment = col.w_virt_pot_temp_moment.const_array();
    const auto layout = col.layout;
    const Box plane_box = amrex::makeSlab(mfi.validbox(), 2, layout.kmin);

    store_retained_buoyancy_flux_impl(plane_box, layout, carried, w_virt_pot_temp_moment);
}

void
ClosureDriver::read_retained_values (MultiFab& dst) const
{
    AMREX_ALWAYS_ASSERT(has_retained_values() && has_cloud_cover());
    AMREX_ALWAYS_ASSERT(dst.nComp() == RetainedSlotCount);
    dst.ParallelCopy(m_retained_turb_cc, 0, Retained_tk, 3);
    dst.ParallelCopy(m_retained_wthv_moment_cc, 0, Retained_wthv_moment, 1);
    dst.ParallelCopy(m_cloud_cover_cc, 0, Retained_cloud_cover, 1);
}

void
ClosureDriver::write_retained_values (const MultiFab& src)
{
    AMREX_ALWAYS_ASSERT(src.nComp() == RetainedSlotCount);
    const BoxArray& ba = src.boxArray();
    const DistributionMapping& dm = src.DistributionMap();
    m_retained_turb_cc.define(ba, dm, 3, 0);
    m_retained_wthv_moment_cc.define(ba, dm, 1, 0);
    m_cloud_cover_cc.define(ba, dm, 1, 0);
    MultiFab::Copy(m_retained_turb_cc, src, Retained_tk, 0, 3, 0);
    MultiFab::Copy(m_retained_wthv_moment_cc, src, Retained_wthv_moment, 0, 1, 0);
    MultiFab::Copy(m_cloud_cover_cc, src, Retained_cloud_cover, 0, 1, 0);
    m_retained_turb_valid = true;
}

void
ClosureDriver::write_retained_unknown (MultiFab& mf)
{
    AMREX_ALWAYS_ASSERT(mf.nComp() == RetainedSlotCount);
    mf.setVal(0.0);
    mf.setVal(-1.0, Retained_cloud_cover, 1);
}

void
ClosureDriver::advance (MultiFab& cons,
                     MultiFab& xvel,
                     MultiFab& yvel,
                     MultiFab& zvel,
                     MultiFab* stress13_mf,
                     MultiFab* stress23_mf,
                     MultiFab* heat_flux_zface,
                     MultiFab* vap_flux3,
                     MultiFab* turb_diffusivity,
                     MultiFab& z_phys_nd,
                     const Geometry& geom,
                     double dt,
                     const MultiFab* map_factor_x,
                     const MultiFab* map_factor_y)
{
    BL_PROFILE("LEGACY_CLOSURE_PBL::advance");

    demand_full_height_shoc_boxes(cons.boxArray(), geom.Domain());

    m_mcoef_state_ptr = &cons;
    m_heat_flux_ptr = heat_flux_zface;
    m_moisture_flux_ptr = vap_flux3;
    m_stress_xz_ptr = stress13_mf;
    m_stress_yz_ptr = stress23_mf;
    m_diffusivities_ptr = turb_diffusivity;

    apply_periodic_face_impl(xvel, geom);
    apply_periodic_face_impl(yvel, geom);
    if (m_stress_xz_ptr) {
        apply_periodic_face_impl(*m_stress_xz_ptr, geom);
    }
    if (m_stress_yz_ptr) {
        apply_periodic_face_impl(*m_stress_yz_ptr, geom);
    }

    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::allocate_if_needed");
        allocate_if_needed(cons, xvel, yvel, *turb_diffusivity);
    }

    std::string error_message;
    if (!closure_driver_state_update_layout_supported(m_moisture_comp_ids, cons.nComp(),
                                                    error_message)) {
        amrex::Abort(error_message.c_str());
    }

    const amrex::Long local_box_count = cons.local_size();
    AMREX_ALWAYS_ASSERT(local_box_count >= amrex::Long{0});
    const amrex::Long workspace_count = static_cast<amrex::Long>(m_column_scratch_pool.size());
    if (workspace_count < local_box_count) {
        const amrex::Long old_size = workspace_count;
        m_column_scratch_pool.resize(static_cast<std::size_t>(local_box_count));
        for (amrex::Long n = old_size; n < local_box_count; ++n) {
            m_column_scratch_pool[static_cast<std::size_t>(n)] =
                std::make_unique<ClosureColumnWorkspace>();
        }
    }

    amrex::Long local_index = 0;
    for (MFIter mfi(cons, false); mfi.isValid(); ++mfi, ++local_index) {
        AMREX_ALWAYS_ASSERT(
            local_index < static_cast<amrex::Long>(m_column_scratch_pool.size()));
        ClosureColumnWorkspace& workspace =
            *m_column_scratch_pool[static_cast<std::size_t>(local_index)];
        const Box& vbx = mfi.validbox();
        const ShocColumnGrid valid_column_layout = make_closure_layout(vbx, geom);
        {
            BL_PROFILE("LEGACY_CLOSURE_PBL::advance::define_column_data");
            workspace.reserve_column_capacity(valid_column_layout, amrex::The_Async_Arena(),
                                      sgs_pbl::preferred_init_location());
        }
        ShocColumnFields& col = workspace.col;
        {
            BL_PROFILE("LEGACY_CLOSURE_PBL::advance::preprocess");
            ShocColumnFiller::load_column_inputs(col, mfi, cons, xvel, yvel, zvel,
                                         heat_flux_zface, vap_flux3, stress13_mf, stress23_mf, z_phys_nd, geom,
                                         m_moisture_comp_ids);
        }
        {
            bool has_mapfac   = (map_factor_x && map_factor_y);
            const auto mx = (has_mapfac) ? map_factor_x->const_array(mfi) : Array4<const Real> {};
            const auto my = (has_mapfac) ? map_factor_y->const_array(mfi) : Array4<const Real> {};
            auto map_factor_area = col.map_factor_area.array();
            const auto layout = col.layout;
            ParallelFor(makeSlab(vbx, 2, vbx.smallEnd(2)), [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                map_factor_area(closure_column_index(layout, i, j),0,0) = (has_mapfac) ? mx(i,j,0) * my(i,j,0) : Real(1.0);
            });
        }
        {
            BL_PROFILE("LEGACY_CLOSURE_PBL::advance::seed_retained_buoyancy_flux");
            seed_retained_buoyancy_flux(col, mfi);
        }
        {
            BL_PROFILE("LEGACY_CLOSURE_PBL::advance::seed_retained_turbulence");
            seed_retained_turbulence(col, mfi, cons, *turb_diffusivity);
        }
        const auto dx = CellSpacingArray(geom);
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::save_baseline_state");
        ShocDiffusionSolver::save_baseline_state(col);
        ClosureDiagnostics::diagnose_before_solve(col, m_run_options, dx[0], dx[1], dt);
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::implicit");
        ShocDiffusionSolver::advance_column_diffusion(col, m_run_options, dt);
        ClosureDiagnostics::diagnose_after_solve(col, m_run_options, dt);
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::finalize");
        ShocDiffusionSolver::finalize_cell_state(col, m_run_options, dt);
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::debug_faulty_column");
        validate_column_fields(col, mfi, z_phys_nd, heat_flux_zface, vap_flux3, stress13_mf, stress23_mf, geom, dt);
        {
            BL_PROFILE("LEGACY_CLOSURE_PBL::advance::store_retained_buoyancy_flux");
            store_retained_buoyancy_flux(col, mfi);
        }
        {
            BL_PROFILE("LEGACY_CLOSURE_PBL::advance::store_retained_turbulence");
            store_retained_turbulence(col, mfi);
        }

        auto eddy_coeff_arr = m_mixing_coeffs_cc.array(mfi);
        auto pot_temp_tendency_mut = m_theta_forcing_cc.array(mfi);
        auto vapor_tendency = m_qv_forcing_cc.array(mfi);
        auto cloud_water_tendency = m_qc_forcing_cc.array(mfi);
        auto cloud_ice_tendency = m_qi_forcing_cc.array(mfi);
        auto tkin_tendency = m_tke_forcing_cc.array(mfi);
        auto u_tendency_cc = m_u_forcing_cc.array(mfi);
        auto v_tendency_cc = m_v_forcing_cc.array(mfi);
        auto pbl_height_arr = m_pbl_height_cc.array(mfi);
        auto applied_sensible_flux_arr = m_mcoef_sensible_flux_cc.array(mfi);
        auto applied_latent_flux_arr = m_mcoef_latent_flux_cc.array(mfi);
        auto shoc_friction_vel_arr = m_friction_vel_cc.array(mfi);
        auto shoc_mo_len_arr = m_mo_len_cc.array(mfi);
        auto shoc_cloud_frac_arr = m_cloud_cover_cc.array(mfi);
        auto shoc_condensate_arr = m_cloud_liquid_cc.array(mfi);
        auto shoc_condensate_var_arr = m_ql_moment_cc.array(mfi);
        auto shoc_condensation_arr = m_condensate_cc.array(mfi);
        auto w_moment_arr = m_w_moment_cc.array(mfi);
        auto w_condensate_moment_arr = m_wqls_moment_cc.array(mfi);
        auto w_virt_pot_temp_moment_arr = m_wthv_moment_cc.array(mfi);
        auto liq_pot_temp_moment_arr = m_thl_moment_cc.array(mfi);
        auto qtot_moment_arr = m_qw_moment_cc.array(mfi);
        auto qtot_liq_pot_temp_moment_arr = m_qwthl_moment_cc.array(mfi);
        auto w_liq_pot_temp_moment_arr = m_wthl_moment_cc.array(mfi);
        auto w_qtot_moment_arr = m_wqw_moment_cc.array(mfi);
        auto w_third_arr = m_w_third_cc.array(mfi);
        auto stability_freq_arr = m_buoyancy_freq_cc.array(mfi);
        auto isotropy_ratio_arr = m_turb_isotropy_cc.array(mfi);
        auto shear_production_arr = m_tke_shear_source_cc.array(mfi);
        auto buoyancy_production_arr = m_tke_buoyancy_source_cc.array(mfi);
        auto tkin_dissipation_arr = m_tke_dissipation_cc.array(mfi);

        const auto shoc_mixing_len = col.shoc_mixing_len.const_array();
        const auto bl_height = col.bl_height.const_array();
        const auto surf_sensible_flux = col.surf_sensible_flux.const_array();
        const auto surf_latent_flux = col.surf_latent_flux.const_array();
        const auto ustar = col.ustar.const_array();
        const auto mo_length = col.mo_length.const_array();
        const auto shoc_cloud_frac = col.shoc_cloud_frac.const_array();
        const auto shoc_condensate = col.shoc_condensate.const_array();
        const auto shoc_condensate_var = col.shoc_condensate_var.const_array();
        const auto shoc_condensation = col.shoc_condensation.const_array();
        const auto w_moment = col.w_moment.const_array();
        const auto w_condensate_moment = col.w_condensate_moment.const_array();
        const auto w_virt_pot_temp_moment = col.w_virt_pot_temp_moment.const_array();
        const auto liq_pot_temp_moment = col.liq_pot_temp_moment.const_array();
        const auto qtot_moment = col.qtot_moment.const_array();
        const auto qtot_liq_pot_temp_moment = col.qtot_liq_pot_temp_moment.const_array();
        const auto w_liq_pot_temp_moment = col.w_liq_pot_temp_moment.const_array();
        const auto w_qtot_moment = col.w_qtot_moment.const_array();
        const auto w3 = col.w3.const_array();
        const auto stability_freq = col.stability_freq.const_array();
        const auto isotropy_ratio = col.isotropy_ratio.const_array();
        const auto shear_production = col.shear_production.const_array();
        const auto buoyancy_production = col.buoyancy_production.const_array();
        const auto tkin_dissipation = col.tkin_dissipation.const_array();
        const auto tk = col.tk.const_array();
        const auto tkh = col.tkh.const_array();
        const auto rho = col.rho.const_array();
        const auto zt = col.zt.const_array();
        const auto zi = col.zi.const_array();
        const auto column_pot_temp_tendency = col.pot_temp_tendency.const_array();
        const auto column_vapor_tendency = col.vapor_tendency.const_array();
        const auto column_cloud_water_tendency = col.cloud_water_tendency.const_array();
        const auto column_cloud_ice_tendency = col.cloud_ice_tendency.const_array();
        const auto column_tkin_tendency = col.tkin_tendency.const_array();
        const auto column_u_tendency = col.wind_u_tend.const_array();
        const auto column_v_tendency = col.wind_v_tend.const_array();
        const auto layout = col.layout;
        const Box plane_box = amrex::makeSlab(vbx, 2, layout.kmin);
        {
            BL_PROFILE("LEGACY_CLOSURE_PBL::advance::writeback");
            ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                const int ic = closure_column_index(layout, i, j);
                const int k0 = layout.kmin;
                const Real rho_sfc_cell = rho(ic,0,0);
                for (int kk = 0; kk < layout.nlev; ++kk) {
                    const int k = layout.kmin + kk;
                    const Real l = shoc_mixing_len(ic,kk,0);
                    const Real km = tk(ic,kk,0);
                    const Real kh = tkh(ic,kk,0);

                    eddy_coeff_arr(i,j,k,EddyCoeffIds::Viscosity_v) = rho(ic,kk,0) * km;
                    eddy_coeff_arr(i,j,k,EddyCoeffIds::PotTemp_v) = rho(ic,kk,0) * kh;
                    eddy_coeff_arr(i,j,k,EddyCoeffIds::TurbEnergy_v) = rho(ic,kk,0) * kh;
                    eddy_coeff_arr(i,j,k,EddyCoeffIds::Tracer_v) = rho(ic,kk,0) * kh;
                    eddy_coeff_arr(i,j,k,EddyCoeffIds::Q_v) = rho(ic,kk,0) * kh;
                    eddy_coeff_arr(i,j,k,EddyCoeffIds::MixingLength) = l;

                    pot_temp_tendency_mut(i,j,k) = column_pot_temp_tendency(ic,kk,0);
                    vapor_tendency(i,j,k) = column_vapor_tendency(ic,kk,0);
                    cloud_water_tendency(i,j,k) = column_cloud_water_tendency(ic,kk,0);
                    cloud_ice_tendency(i,j,k) = column_cloud_ice_tendency(ic,kk,0);
                    tkin_tendency(i,j,k) = column_tkin_tendency(ic,kk,0);
                    u_tendency_cc(i,j,k) = column_u_tendency(ic,kk,0);
                    v_tendency_cc(i,j,k) = column_v_tendency(ic,kk,0);
                }
                applied_sensible_flux_arr(i,j,k0) = rho_sfc_cell * surf_sensible_flux(ic,0,0);
                applied_latent_flux_arr(i,j,k0) = rho_sfc_cell * surf_latent_flux(ic,0,0);
                shoc_friction_vel_arr(i,j,k0) = ustar(ic,0,0);
                shoc_mo_len_arr(i,j,k0) = mo_length(ic,0,0);
            });

            ParallelFor(plane_box, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                const int ic = closure_column_index(layout, i, j);
                for (int kk = 0; kk < layout.nlev; ++kk) {
                    const int k = layout.kmin + kk;
                    pbl_height_arr(i,j,k) = bl_height(ic,0,0);
                    shoc_cloud_frac_arr(i,j,k) = shoc_cloud_frac(ic,kk,0);
                    shoc_condensate_arr(i,j,k) = shoc_condensate(ic,kk,0);
                    shoc_condensate_var_arr(i,j,k) = shoc_condensate_var(ic,kk,0);
                    shoc_condensation_arr(i,j,k) = shoc_condensation(ic,kk,0);
                    w_moment_arr(i,j,k) = w_moment(ic,kk,0);
                    w_condensate_moment_arr(i,j,k) = w_condensate_moment(ic,kk,0);
                    w_virt_pot_temp_moment_arr(i,j,k) = w_virt_pot_temp_moment(ic,kk,0);
                    stability_freq_arr(i,j,k) = stability_freq(ic,kk,0);
                    isotropy_ratio_arr(i,j,k) = isotropy_ratio(ic,kk,0);
                    liq_pot_temp_moment_arr(i,j,k) = interp_linear_at(zi(ic,kk,0), zi(ic,kk+1,0),
                                                                liq_pot_temp_moment(ic,kk,0), liq_pot_temp_moment(ic,kk+1,0),
                                                                zt(ic,kk,0));
                    qtot_moment_arr(i,j,k) = interp_linear_at(zi(ic,kk,0), zi(ic,kk+1,0),
                                                               qtot_moment(ic,kk,0), qtot_moment(ic,kk+1,0),
                                                               zt(ic,kk,0));
                    qtot_liq_pot_temp_moment_arr(i,j,k) = interp_linear_at(zi(ic,kk,0), zi(ic,kk+1,0),
                                                                  qtot_liq_pot_temp_moment(ic,kk,0), qtot_liq_pot_temp_moment(ic,kk+1,0),
                                                                  zt(ic,kk,0));
                    w_liq_pot_temp_moment_arr(i,j,k) = interp_linear_at(zi(ic,kk,0), zi(ic,kk+1,0),
                                                                 w_liq_pot_temp_moment(ic,kk,0), w_liq_pot_temp_moment(ic,kk+1,0),
                                                                 zt(ic,kk,0));
                    w_qtot_moment_arr(i,j,k) = interp_linear_at(zi(ic,kk,0), zi(ic,kk+1,0),
                                                                w_qtot_moment(ic,kk,0), w_qtot_moment(ic,kk+1,0),
                                                                zt(ic,kk,0));
                    w_third_arr(i,j,k) = interp_linear_at(zi(ic,kk,0), zi(ic,kk+1,0),
                                                           w3(ic,kk,0), w3(ic,kk+1,0),
                                                           zt(ic,kk,0));
                    shear_production_arr(i,j,k) = shear_production(ic,kk,0);
                    buoyancy_production_arr(i,j,k) = buoyancy_production(ic,kk,0);
                    tkin_dissipation_arr(i,j,k) = tkin_dissipation(ic,kk,0);
                }
            });
        }

    }

    {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::tendency_interpolation");
        m_u_forcing_cc.FillBoundary(geom.periodicity());
        m_v_forcing_cc.FillBoundary(geom.periodicity());

        const auto dom = geom.Domain();
        const int ilo = dom.smallEnd(0);
        const int ihi = dom.bigEnd(0);
        const int jlo = dom.smallEnd(1);
        const int jhi = dom.bigEnd(1);
        const bool level_wraps_x = geom.isPeriodic(0);
        const bool level_wraps_y = geom.isPeriodic(1);

        for (MFIter mfi(m_u_forcing_cc, false); mfi.isValid(); ++mfi) {
            const Box& cell_center_region = mfi.validbox();
            const Box x_face_bx = amrex::surroundingNodes(cell_center_region, 0);
            const Box y_face_bx = amrex::surroundingNodes(cell_center_region, 1);
            const auto x_vel_cc = m_u_forcing_cc.const_array(mfi);
            const auto y_vel_cc = m_v_forcing_cc.const_array(mfi);
            auto u_tend_face = m_u_forcing_fc.array(mfi);
            auto v_tend_face = m_v_forcing_fc.array(mfi);

            ParallelFor(x_face_bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int il = neighbor_index_clamped(i - 1, ilo, ihi, level_wraps_x);
                const int ir = neighbor_index_clamped(i,     ilo, ihi, level_wraps_x);
                u_tend_face(i,j,k) = 0.5_rt * (x_vel_cc(il,j,k) + x_vel_cc(ir,j,k));
            });

            ParallelFor(y_face_bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int jb = neighbor_index_clamped(j - 1, jlo, jhi, level_wraps_y);
                const int jt = neighbor_index_clamped(j,     jlo, jhi, level_wraps_y);
                v_tend_face(i,j,k) = 0.5_rt * (y_vel_cc(i,jb,k) + y_vel_cc(i,jt,k));
            });
        }
    }

    apply_periodic_face_impl(m_u_forcing_fc, geom);
    apply_periodic_face_impl(m_v_forcing_fc, geom);

    BL_PROFILE("LEGACY_CLOSURE_PBL::advance::state_update");
    commit_state_update(cons, xvel, yvel, dt);

    if (updates_momentum_state()) {
        apply_periodic_face_impl(xvel, geom);
        apply_periodic_face_impl(yvel, geom);
    }

    m_retained_turb_valid = true;
    ++m_advance_count;
    if (m_run_options.debug_run_report) {
        BL_PROFILE("LEGACY_CLOSURE_PBL::advance::debug_run_report");
        emit_debug_summary(dt);
    }
}

void
ClosureDriver::compute_diffusivities () const
{
    BL_PROFILE("LEGACY_CLOSURE_PBL::compute_diffusivities");

    AMREX_ALWAYS_ASSERT(m_diffusivities_ptr != nullptr);
    m_diffusivities_ptr->setVal(0.0, k_shoc_vert_eddy_comp, k_shoc_vert_eddy_count,
                             m_diffusivities_ptr->nGrow());
    MultiFab::Copy(*m_diffusivities_ptr, m_mixing_coeffs_cc,
                   EddyCoeffIds::MixingLength, EddyCoeffIds::MixingLength, 1, 0);
}

void
ClosureDriver::apply_diffusive_stresses () const
{
    BL_PROFILE("LEGACY_CLOSURE_PBL::apply_diffusive_stresses");

    if (!m_heat_flux_ptr || !m_moisture_flux_ptr) {
        return;
    }

    for (MFIter mfi(*m_heat_flux_ptr, false); mfi.isValid(); ++mfi) {
        const Box& cc_valid_box = mfi.validbox();
        const Box& valid_box_xz = convert(cc_valid_box, IntVect(1,0,1));
        const Box& valid_box_yz = convert(cc_valid_box, IntVect(0,1,1));
        auto hfx = m_heat_flux_ptr->array(mfi);
        auto qfx = m_moisture_flux_ptr->array(mfi);

        ParallelFor(cc_valid_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            hfx(i,j,k) = 0.0;
            qfx(i,j,k) = 0.0;
        });

        if (m_stress_xz_ptr && m_stress_yz_ptr) {
            auto stress13_mf = m_stress_xz_ptr->array(mfi);
            auto stress23_mf = m_stress_yz_ptr->array(mfi);
            ParallelFor(valid_box_xz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                stress13_mf(i,j,k) = 0.0;
            });
            ParallelFor(valid_box_yz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                stress23_mf(i,j,k) = 0.0;
            });
        }
    }
}

void
ClosureDriver::accumulate_fast_forcing (Vector<MultiFab>& S_rhs) const
{
    AMREX_ALWAYS_ASSERT(m_mcoef_state_ptr != nullptr);

    amrex::ignore_unused(S_rhs);
}

void
ClosureDriver::accumulate_slow_forcing (const MFIter& mfi,
                           const Box& tbx,
                           const Array4<Real>& cell_tendency) const
{
    AMREX_ALWAYS_ASSERT(m_mcoef_state_ptr != nullptr);
    amrex::ignore_unused(mfi, tbx, cell_tendency);
}

bool
ClosureDriver::updates_momentum_state () const
{
    return subgrid_momentum_is_state_update(m_run_options.subgrid_momentum_mode);
}

bool
ClosureDriver::suppresses_momentum_mixing () const
{
    return tke_disables_momentum_transport(m_run_options.subgrid_momentum_mode);
}

bool
ClosureDriver::owns_scalar_sfc_fluxes () const
{
    return true;
}

void
ClosureDriver::commit_state_update (MultiFab& cons,
                                MultiFab& xvel,
                                MultiFab& yvel,
                                double dt) const
{
    AMREX_ALWAYS_ASSERT(dt > 0.0);

    add_conserved_tendencies_impl(cons,
                                 m_theta_forcing_cc,
                                 m_qv_forcing_cc,
                                 m_qc_forcing_cc,
                                 m_qi_forcing_cc,
                                 m_tke_forcing_cc,
                                 m_moisture_comp_ids.qv,
                                 m_moisture_comp_ids.qc,
                                 m_moisture_comp_ids.qi,
                                 m_run_options,
                                 dt);

    if (updates_momentum_state()) {
        add_face_velocity_tendency_impl(xvel, m_u_forcing_fc, dt);
        add_face_velocity_tendency_impl(yvel, m_v_forcing_fc, dt);
    }
}

void
ClosureDriver::validate_column_fields (const ShocColumnFields& col,
                                    const MFIter& mfi,
                                    const MultiFab& z_phys_nd,
                                    const MultiFab* heat_flux_zface,
                                    const MultiFab* vap_flux3,
                                    const MultiFab* stress13_mf,
                                    const MultiFab* stress23_mf,
                                    const Geometry& geom,
                                    double implicit_timestep) const
{
    amrex::ignore_unused(geom, implicit_timestep);

    if (!m_run_options.debug_faulty_column) {
        return;
    }

    AMREX_ALWAYS_ASSERT(m_mcoef_state_ptr != nullptr);
    log_shoc_debug_settings_once(m_run_options);

    const auto conserved_host = stage_fab_on_host((*m_mcoef_state_ptr)[mfi]);
    const auto z_node_host = stage_fab_on_host(z_phys_nd[mfi]);
    const auto pot_temp_tendency_host = stage_fab_on_host(col.pot_temp_tendency);
    const auto vapor_tendency_host = stage_fab_on_host(col.vapor_tendency);
    const auto cloud_water_tendency_host = stage_fab_on_host(col.cloud_water_tendency);
    const auto cloud_ice_tendency_host = stage_fab_on_host(col.cloud_ice_tendency);
    const auto tkin_tendency_host = stage_fab_on_host(col.tkin_tendency);
    const auto u_tendency_host = stage_fab_on_host(col.wind_u_tend);
    const auto v_tendency_host = stage_fab_on_host(col.wind_v_tend);
    const auto p_center_host = stage_fab_on_host(col.mid_pressure);
    const auto p_iface_host = stage_fab_on_host(col.p_int);
    const auto z_center_host = stage_fab_on_host(col.zt);
    const auto z_iface_host = stage_fab_on_host(col.zi);
    const auto cell_dz_host = stage_fab_on_host(col.dz);
    const auto density_host = stage_fab_on_host(col.rho);
    const auto theta_col_host = stage_fab_on_host(col.pottemp);
    const auto liq_pot_temp_host = stage_fab_on_host(col.liq_pot_temp);
    const auto pot_temp_baseline_host = stage_fab_on_host(col.pot_temp_base);
    const auto liq_pot_temp_baseline_host = stage_fab_on_host(col.theta_liq_base);
    const auto vapor_baseline_host = stage_fab_on_host(col.vapor_base);
    const auto cloud_water_baseline_host = stage_fab_on_host(col.liq_base);
    const auto cloud_ice_baseline_host = stage_fab_on_host(col.ice_base);
    const auto tkin_baseline_host = stage_fab_on_host(col.tke_reference_fab);
    const auto virt_pot_temp_host = stage_fab_on_host(col.theta_virtual);
    const auto vap_host_fab = stage_fab_on_host(col.qv);
    const auto cloud_water_host = stage_fab_on_host(col.qc);
    const auto cloud_ice_host = stage_fab_on_host(col.qi);
    const auto qtot_host = stage_fab_on_host(col.qw);
    const auto temperature_host = stage_fab_on_host(col.tabs);
    const auto exner_fn_host = stage_fab_on_host(col.pressure_ratio_pow);
    const auto host_static_energy_host = stage_fab_on_host(col.dry_static_energy);
    const auto bl_depth_host = stage_fab_on_host(col.bl_height);
    const auto mo_len_host = stage_fab_on_host(col.mo_length);
    const auto friction_vel_host = stage_fab_on_host(col.ustar);
    const auto shoc_mixing_len_host = stage_fab_on_host(col.shoc_mixing_len);
    const auto stability_freq_host = stage_fab_on_host(col.stability_freq);
    const auto isotropy_ratio_host = stage_fab_on_host(col.isotropy_ratio);
    const auto mom_coeff_host = stage_fab_on_host(col.tk);
    const auto heat_coeff_host = stage_fab_on_host(col.tkh);
    const auto shear_production_host = stage_fab_on_host(col.shear_production);
    const auto buoyancy_production_host = stage_fab_on_host(col.buoyancy_production);
    const auto tkin_dissipation_host = stage_fab_on_host(col.tkin_dissipation);
    const auto tkin_host = stage_fab_on_host(col.tke);
    const auto w_moment_host = stage_fab_on_host(col.w_moment);
    const auto w_virt_pot_temp_moment_host = stage_fab_on_host(col.w_virt_pot_temp_moment);
    const auto shoc_cloud_frac_host = stage_fab_on_host(col.shoc_cloud_frac);
    const auto shoc_condensate_host = stage_fab_on_host(col.shoc_condensate);
    const auto shoc_condensate_var_host = stage_fab_on_host(col.shoc_condensate_var);
    const auto shoc_condensation_host = stage_fab_on_host(col.shoc_condensation);
    const auto shoc_evaporation_host = stage_fab_on_host(col.condensate_evap);
    const auto w_condensate_moment_host = stage_fab_on_host(col.w_condensate_moment);
    const auto liq_pot_temp_moment_host = stage_fab_on_host(col.liq_pot_temp_moment);
    const auto qtot_moment_host = stage_fab_on_host(col.qtot_moment);
    const auto qtot_liq_pot_temp_moment_host = stage_fab_on_host(col.qtot_liq_pot_temp_moment);
    const auto w_liq_pot_temp_moment_host = stage_fab_on_host(col.w_liq_pot_temp_moment);
    const auto w_qtot_moment_host = stage_fab_on_host(col.w_qtot_moment);
    const auto uw_moment_host = stage_fab_on_host(col.uw_cov);
    const auto vw_moment_host = stage_fab_on_host(col.vw_cov);
    const auto w_tkin_moment_host = stage_fab_on_host(col.tke_transport_cov);
    const auto w_third_host = stage_fab_on_host(col.w3);
    const auto surf_sensible_flux_host = stage_fab_on_host(col.surf_sensible_flux);
    const auto surf_latent_flux_host = stage_fab_on_host(col.surf_latent_flux);
    const auto surf_stress_u_host = stage_fab_on_host(col.surf_stress_u);
    const auto surf_stress_v_host = stage_fab_on_host(col.surf_stress_v);
    const auto heat_flux_host = heat_flux_zface ? stage_fab_on_host((*heat_flux_zface)[mfi]) : FArrayBox();
    const auto moist_flux_host = vap_flux3 ? stage_fab_on_host((*vap_flux3)[mfi]) : FArrayBox();
    const auto stress_xz_host = stress13_mf ? stage_fab_on_host((*stress13_mf)[mfi]) : FArrayBox();
    const auto stress_yz_host = stress23_mf ? stage_fab_on_host((*stress23_mf)[mfi]) : FArrayBox();

    const auto z_field_view = z_node_host.const_array();
    const auto cell_state_arr = conserved_host.const_array();
    const auto pot_temp_tendency_arr = pot_temp_tendency_host.const_array();
    const auto vapor_tendency_arr = vapor_tendency_host.const_array();
    const auto cloud_water_tendency_arr = cloud_water_tendency_host.const_array();
    const auto cloud_ice_tendency_arr = cloud_ice_tendency_host.const_array();
    const auto tkin_tendency_arr = tkin_tendency_host.const_array();
    const auto u_tendency_arr = u_tendency_host.const_array();
    const auto v_tendency_arr = v_tendency_host.const_array();
    const auto cell_dz_arr = cell_dz_host.const_array();

    std::vector<ShocColumnFaultRecord> reports;
    reports.reserve(static_cast<std::size_t>(col.layout.ncell * col.layout.nlev));

    auto push_fault_if_bad = [&] (int i, int j, int k, int kk, int ic,
                          const char* name, Real value, Real threshold) {
        if (!std::isfinite(value)) {
            reports.push_back(ShocColumnFaultRecord{
                std::numeric_limits<Real>::infinity(),
                std::string(name) + " nonfinite",
                mfi.index(), i, j, k, kk, ic
            });
            return;
        }
        const Real value_magnitude = amrex::Math::abs(value);
        const Real ratio = value_magnitude / threshold;
        if (ratio > 1.0_rt) {
            std::ostringstream oss;
            oss << name << " |value|=" << value_magnitude << " threshold=" << threshold;
            reports.push_back(ShocColumnFaultRecord{ratio, oss.str(), mfi.index(), i, j, k, kk, ic});
        }
    };

    auto push_fault_if_bad_geom = [&] (int i, int j, int k, int kk, int ic, Real level_spacing) {
        if (!std::isfinite(level_spacing)) {
            reports.push_back(ShocColumnFaultRecord{
                std::numeric_limits<Real>::infinity(),
                "dz nonfinite",
                mfi.index(), i, j, k, kk, ic
            });
        } else if (level_spacing <= 0.0_rt) {
            reports.push_back(ShocColumnFaultRecord{
                std::numeric_limits<Real>::infinity(),
                "dz <= 0",
                mfi.index(), i, j, k, kk, ic
            });
        } else if (level_spacing < m_run_options.debug_faulty_column_min_dz) {
            std::ostringstream oss;
            oss << "dz below minimum |dz|=" << level_spacing
                << " min_dz=" << m_run_options.debug_faulty_column_min_dz;
            reports.push_back(ShocColumnFaultRecord{
                m_run_options.debug_faulty_column_min_dz / level_spacing,
                oss.str(),
                mfi.index(), i, j, k, kk, ic
            });
        }
    };

    for (int j = col.layout.jmin; j < col.layout.jmin + col.layout.ny; ++j) {
        for (int i = col.layout.imin; i < col.layout.imin + col.layout.nx; ++i) {
            const int ic = closure_column_index(col.layout, i, j);
            for (int kk = 0; kk < col.layout.nlev; ++kk) {
                const int k = col.layout.kmin + kk;
                const Real level_spacing = cell_dz_arr(ic, kk, 0);
                push_fault_if_bad_geom(i, j, k, kk, ic, level_spacing);

                push_fault_if_bad(i, j, k, kk, ic, "pot_temp_tendency", pot_temp_tendency_arr(ic, kk, 0), m_run_options.debug_faulty_column_theta_tend_limit);
                push_fault_if_bad(i, j, k, kk, ic, "vapor_tendency", vapor_tendency_arr(ic, kk, 0), m_run_options.debug_faulty_column_q_tend_limit);
                push_fault_if_bad(i, j, k, kk, ic, "cloud_water_tendency", cloud_water_tendency_arr(ic, kk, 0), m_run_options.debug_faulty_column_q_tend_limit);
                push_fault_if_bad(i, j, k, kk, ic, "cloud_ice_tendency", cloud_ice_tendency_arr(ic, kk, 0), m_run_options.debug_faulty_column_q_tend_limit);
                push_fault_if_bad(i, j, k, kk, ic, "stability_freq", stability_freq_host.const_array()(ic, kk, 0), m_run_options.debug_faulty_column_buoy_freq_limit);
                push_fault_if_bad(i, j, k, kk, ic, "liq_pot_temp_moment", liq_pot_temp_moment_host.const_array()(ic, kk, 0), m_run_options.debug_faulty_column_scalar_moment_limit);
                push_fault_if_bad(i, j, k, kk, ic, "qtot_moment", qtot_moment_host.const_array()(ic, kk, 0), m_run_options.debug_faulty_column_scalar_moment_limit);
                push_fault_if_bad(i, j, k, kk, ic, "qtot_liq_pot_temp_moment", qtot_liq_pot_temp_moment_host.const_array()(ic, kk, 0), m_run_options.debug_faulty_column_scalar_moment_limit);
                push_fault_if_bad(i, j, k, kk, ic, "w_liq_pot_temp_moment", w_liq_pot_temp_moment_host.const_array()(ic, kk, 0), m_run_options.debug_faulty_column_scalar_moment_limit);
                push_fault_if_bad(i, j, k, kk, ic, "w_qtot_moment", w_qtot_moment_host.const_array()(ic, kk, 0), m_run_options.debug_faulty_column_scalar_moment_limit);

                const Real probe_values[] = {
                    density_host.const_array()(ic, kk, 0),
                    theta_col_host.const_array()(ic, kk, 0),
                    liq_pot_temp_host.const_array()(ic, kk, 0),
                    virt_pot_temp_host.const_array()(ic, kk, 0),
                    vap_host_fab.const_array()(ic, kk, 0),
                    cloud_water_host.const_array()(ic, kk, 0),
                    cloud_ice_host.const_array()(ic, kk, 0),
                    qtot_host.const_array()(ic, kk, 0),
                    temperature_host.const_array()(ic, kk, 0),
                    exner_fn_host.const_array()(ic, kk, 0),
                    p_center_host.const_array()(ic, kk, 0),
                    host_static_energy_host.const_array()(ic, kk, 0),
                    bl_depth_host.const_array()(ic, 0, 0),
                    mo_len_host.const_array()(ic, 0, 0),
                    friction_vel_host.const_array()(ic, 0, 0),
                    shoc_mixing_len_host.const_array()(ic, kk, 0),
                    isotropy_ratio_host.const_array()(ic, kk, 0),
                    mom_coeff_host.const_array()(ic, kk, 0),
                    heat_coeff_host.const_array()(ic, kk, 0),
                    shear_production_host.const_array()(ic, kk, 0),
                    buoyancy_production_host.const_array()(ic, kk, 0),
                    tkin_dissipation_host.const_array()(ic, kk, 0),
                    w_moment_host.const_array()(ic, kk, 0),
                    w_virt_pot_temp_moment_host.const_array()(ic, kk, 0),
                    shoc_cloud_frac_host.const_array()(ic, kk, 0),
                    shoc_condensate_host.const_array()(ic, kk, 0),
                    shoc_condensate_var_host.const_array()(ic, kk, 0),
                    shoc_condensation_host.const_array()(ic, kk, 0),
                    shoc_evaporation_host.const_array()(ic, kk, 0),
                    w_condensate_moment_host.const_array()(ic, kk, 0),
                    liq_pot_temp_moment_host.const_array()(ic, kk, 0),
                    qtot_moment_host.const_array()(ic, kk, 0),
                    qtot_liq_pot_temp_moment_host.const_array()(ic, kk, 0),
                    w_liq_pot_temp_moment_host.const_array()(ic, kk, 0),
                    w_qtot_moment_host.const_array()(ic, kk, 0),
                    uw_moment_host.const_array()(ic, kk, 0),
                    vw_moment_host.const_array()(ic, kk, 0),
                    w_tkin_moment_host.const_array()(ic, kk, 0),
                    w_third_host.const_array()(ic, kk, 0),
                    pot_temp_tendency_arr(ic, kk, 0),
                    vapor_tendency_arr(ic, kk, 0),
                    cloud_water_tendency_arr(ic, kk, 0),
                    cloud_ice_tendency_arr(ic, kk, 0),
                    tkin_tendency_arr(ic, kk, 0),
                    u_tendency_arr(ic, kk, 0),
                    v_tendency_arr(ic, kk, 0)
                };
                for (Real value : probe_values) {
                    if (std::isfinite(value)) { continue; }
                    reports.push_back(ShocColumnFaultRecord{
                        std::numeric_limits<Real>::infinity(),
                        "key field nonfinite",
                        mfi.index(), i, j, k, kk, ic
                    });
                    break;
                }
            }
        }
    }

    if (reports.empty()) {
        return;
    }

    std::stable_sort(reports.begin(), reports.end(),
                     [] (const ShocColumnFaultRecord& a, const ShocColumnFaultRecord& b) {
                         return a.fault_score > b.fault_score;
                     });

    const int record_limit = std::min(m_run_options.debug_faulty_column_max_reports,
                                     static_cast<int>(reports.size()));

    const auto rho_fab_view = density_host.const_array();
    const auto pot_temp_arr = theta_col_host.const_array();
    const auto liq_pot_temp_arr = liq_pot_temp_host.const_array();
    const auto pot_temp_baseline_arr = pot_temp_baseline_host.const_array();
    const auto liq_pot_temp_baseline_arr = liq_pot_temp_baseline_host.const_array();
    const auto vapor_baseline_arr = vapor_baseline_host.const_array();
    const auto cloud_water_baseline_arr = cloud_water_baseline_host.const_array();
    const auto cloud_ice_baseline_arr = cloud_ice_baseline_host.const_array();
    const auto virt_pot_temp_arr = virt_pot_temp_host.const_array();
    const auto vapor_arr = vap_host_fab.const_array();
    const auto cond_water_view = cloud_water_host.const_array();
    const auto ice_mixratio_arr = cloud_ice_host.const_array();
    const auto qtot_arr = qtot_host.const_array();
    const auto abs_temp_arr = temperature_host.const_array();
    const auto exner_fn_arr = exner_fn_host.const_array();
    const auto p_center_arr = p_center_host.const_array();
    const auto p_iface_arr = p_iface_host.const_array();
    const auto host_static_energy_arr = host_static_energy_host.const_array();
    const auto pbl_height_arr = bl_depth_host.const_array();
    const auto obukhov_length_arr = mo_len_host.const_array();
    const auto ustar_cell_view = friction_vel_host.const_array();
    const auto shoc_mixing_len_arr = shoc_mixing_len_host.const_array();
    const auto stability_freq_arr = stability_freq_host.const_array();
    const auto isotropy_ratio_arr = isotropy_ratio_host.const_array();
    const auto eddy_coeff_arr = mom_coeff_host.const_array();
    const auto heat_coeff_arr = heat_coeff_host.const_array();
    const auto shear_production_arr = shear_production_host.const_array();
    const auto buoyancy_production_arr = buoyancy_production_host.const_array();
    const auto tkin_dissipation_arr = tkin_dissipation_host.const_array();
    const auto tkin_state_arr = tkin_host.const_array();
    const auto tkin_baseline_arr = tkin_baseline_host.const_array();
    const auto w_moment_arr = w_moment_host.const_array();
    const auto w_virt_pot_temp_moment_arr = w_virt_pot_temp_moment_host.const_array();
    const auto shoc_cloud_frac_arr = shoc_cloud_frac_host.const_array();
    const auto shoc_condensate_arr = shoc_condensate_host.const_array();
    const auto shoc_condensate_var_arr = shoc_condensate_var_host.const_array();
    const auto shoc_condensation_arr = shoc_condensation_host.const_array();
    const auto shoc_evaporation_arr = shoc_evaporation_host.const_array();
    const auto w_condensate_moment_arr = w_condensate_moment_host.const_array();
    const auto liq_pot_temp_moment_arr = liq_pot_temp_moment_host.const_array();
    const auto qtot_moment_arr = qtot_moment_host.const_array();
    const auto qtot_liq_pot_temp_moment_arr = qtot_liq_pot_temp_moment_host.const_array();
    const auto w_liq_pot_temp_moment_arr = w_liq_pot_temp_moment_host.const_array();
    const auto w_qtot_moment_arr = w_qtot_moment_host.const_array();
    const auto uw_moment_arr = uw_moment_host.const_array();
    const auto vw_moment_arr = vw_moment_host.const_array();
    const auto w_tkin_moment_arr = w_tkin_moment_host.const_array();
    const auto w_third_arr = w_third_host.const_array();
    const auto surf_sensible_flux_arr = surf_sensible_flux_host.const_array();
    const auto surf_latent_flux_arr = surf_latent_flux_host.const_array();
    const auto sfc_tau_u_view = surf_stress_u_host.const_array();
    const auto sfc_tau_v_view = surf_stress_v_host.const_array();
    const bool has_heat_flux = heat_flux_zface && heat_flux_host.box().ok();
    const bool has_moist_flux = vap_flux3 && moist_flux_host.box().ok();
    const bool has_stress_xz = stress13_mf && stress_xz_host.box().ok();
    const bool has_stress_yz = stress23_mf && stress_yz_host.box().ok();

    for (int n = 0; n < record_limit; ++n) {
        const auto& rep = reports[static_cast<std::size_t>(n)];
        const int i = rep.i;
        const int j = rep.j;
        const int k = rep.k;
        const int kk = rep.kk;
        const int ic = rep.ic;

        const auto sample_node_z = [&] (int iii, int jjj, int kkk) -> Real {
            const IntVect iv(iii, jjj, kkk);
            return z_node_host.box().contains(iv) ? z_field_view(iii, jjj, kkk) : std::numeric_limits<Real>::quiet_NaN();
        };

        const Real z_node_ijk = sample_node_z(i, j, k);
        const Real z_node_ip1jk = sample_node_z(i + 1, j, k);
        const Real z_node_ijp1k = sample_node_z(i, j + 1, k);
        const Real z_node_ip1jp1k = sample_node_z(i + 1, j + 1, k);
        const Real z_node_ijkp1 = sample_node_z(i, j, k + 1);
        const Real z_node_ip1jkp1 = sample_node_z(i + 1, j, k + 1);
        const Real z_node_ijp1kp1 = sample_node_z(i, j + 1, k + 1);
        const Real z_node_ip1jp1kp1 = sample_node_z(i + 1, j + 1, k + 1);
        const Real four_node_lower_z = 0.25_rt * (z_node_ijk + z_node_ip1jk + z_node_ijp1k + z_node_ip1jp1k);
        const Real four_node_upper_z = 0.25_rt * (z_node_ijkp1 + z_node_ip1jkp1 + z_node_ijp1kp1 + z_node_ip1jp1kp1);
        const Real four_node_spacing = four_node_upper_z - four_node_lower_z;
        const Real corner_node_spacing = z_node_ijkp1 - z_node_ijk;
        const Real pot_temp_baseline_val = pot_temp_baseline_arr(ic, kk, 0);
        const Real pot_temp_new_val = pot_temp_arr(ic, kk, 0);
        const Real liq_pot_temp_baseline_val = liq_pot_temp_baseline_arr(ic, kk, 0);
        const Real liq_pot_temp_new_val = liq_pot_temp_arr(ic, kk, 0);
        const Real vapor_baseline_val = vapor_baseline_arr(ic, kk, 0);
        const Real cloud_water_baseline_val = cloud_water_baseline_arr(ic, kk, 0);
        const Real cloud_ice_baseline_val = cloud_ice_baseline_arr(ic, kk, 0);
        const Real vapor_new_val = vapor_arr(ic, kk, 0);
        const Real cloud_water_new_val = cond_water_view(ic, kk, 0);
        const Real cloud_ice_new_val = ice_mixratio_arr(ic, kk, 0);
        const Real condensate_baseline = cloud_water_baseline_val + cloud_ice_baseline_val;
        const Real condensate_new = cloud_water_new_val + cloud_ice_new_val;
        const Real qtot_baseline = vapor_baseline_val + cloud_water_baseline_val + cloud_ice_baseline_val;
        const Real qtot_new = vapor_new_val + cloud_water_new_val + cloud_ice_new_val;
        const Real pot_temp_change = pot_temp_new_val - pot_temp_baseline_val;
        const Real vapor_mix_change = vapor_new_val - vapor_baseline_val;
        const Real liq_change = cloud_water_new_val - cloud_water_baseline_val;
        const Real ice_mix_change = cloud_ice_new_val - cloud_ice_baseline_val;
        const Real delta_condensate = condensate_new - condensate_baseline;
        const Real delta_qtot = qtot_new - qtot_baseline;

        const Real dt = static_cast<Real>(implicit_timestep);

        const Real dt_pot_temp_tendency = pot_temp_tendency_arr(ic, kk, 0) * dt;
        const Real dt_vapor_tendency = vapor_tendency_arr(ic, kk, 0) * dt;
        const Real dt_cloud_water_tendency = cloud_water_tendency_arr(ic, kk, 0) * dt;
        const Real dt_cloud_ice_tendency = cloud_ice_tendency_arr(ic, kk, 0) * dt;
        const Real dt_tkin_tendency = tkin_tendency_arr(ic, kk, 0) * dt;
        const Real condensation_increment = shoc_condensation_arr(ic, kk, 0) * dt;
        const Real evaporation_increment = shoc_evaporation_arr(ic, kk, 0) * dt;
        const Real tkin_baseline_val = tkin_baseline_arr(ic, kk, 0);
        std::ostringstream msg;
        msg << "NATIVE_SHOC_BAD_COLUMN_BEGIN\n"
            << "  rank=" << ParallelDescriptor::MyProc()
            << " level=" << m_lev
            << " shoc_call=" << (m_advance_count + 1)
            << " fab_index=" << rep.fab_index
            << " box_valid_lo=(" << mfi.validbox().smallEnd(0) << ","
            << mfi.validbox().smallEnd(1) << ","
            << mfi.validbox().smallEnd(2) << ")"
            << " box_valid_hi=(" << mfi.validbox().bigEnd(0) << ","
            << mfi.validbox().bigEnd(1) << ","
            << mfi.validbox().bigEnd(2) << ")"
            << " layout.nx=" << col.layout.nx
            << " layout.ny=" << col.layout.ny
            << " layout.ncell=" << col.layout.ncell
            << " layout.nlev=" << col.layout.nlev
            << " layout.imin=" << col.layout.imin
            << " layout.jmin=" << col.layout.jmin
            << " layout.kmin=" << col.layout.kmin
            << " layout.kmax=" << col.layout.kmax
            << "\n"
            << "  i=" << i << " j=" << j << " k=" << k
            << " kk=" << kk << " ic=" << ic
            << " fault_score=" << rep.fault_score
            << " reason=" << rep.reason
            << "\n"
            << "  geometry z_node_heights(i,j,k)=" << z_node_ijk
            << " z_node_heights(i+1,j,k)=" << z_node_ip1jk
            << " z_node_heights(i,j+1,k)=" << z_node_ijp1k
            << " z_node_heights(i+1,j+1,k)=" << z_node_ip1jp1k
            << " z_node_heights(i,j,k+1)=" << z_node_ijkp1
            << " z_node_heights(i+1,j,k+1)=" << z_node_ip1jkp1
            << " z_node_heights(i,j+1,k+1)=" << z_node_ijp1kp1
            << " z_node_heights(i+1,j+1,k+1)=" << z_node_ip1jp1kp1
            << "\n"
            << "  four_node_lower_z=" << four_node_lower_z
            << " four_node_upper_z=" << four_node_upper_z
            << " four_node_spacing=" << four_node_spacing
            << " corner_node_spacing=" << corner_node_spacing
            << " dz=" << cell_dz_arr(ic, kk, 0)
            << "\n"
            << "  rho=" << rho_fab_view(ic, kk, 0)
            << " pottemp=" << pot_temp_arr(ic, kk, 0)
            << " liq_pot_temp=" << liq_pot_temp_arr(ic, kk, 0)
            << " theta_virtual=" << virt_pot_temp_arr(ic, kk, 0)
            << " qv=" << vapor_arr(ic, kk, 0)
            << " qc=" << cond_water_view(ic, kk, 0)
            << " qi=" << ice_mixratio_arr(ic, kk, 0)
            << " qw=" << qtot_arr(ic, kk, 0)
            << " tabs=" << abs_temp_arr(ic, kk, 0)
            << " pressure_ratio_pow=" << exner_fn_arr(ic, kk, 0)
            << " mid_pressure=" << p_center_arr(ic, kk, 0)
            << " p_int_lower=" << p_iface_arr(ic, kk, 0)
            << " p_int_upper=" << p_iface_arr(ic, kk + 1, 0)
            << " dry_static_energy=" << host_static_energy_arr(ic, kk, 0)
            << "\n"
            << "  bl_height=" << pbl_height_arr(ic, 0, 0)
            << " mo_length=" << obukhov_length_arr(ic, 0, 0)
            << " ustar=" << ustar_cell_view(ic, 0, 0)
            << " shoc_mixing_len=" << shoc_mixing_len_arr(ic, kk, 0)
            << " Lturb=" << shoc_mixing_len_arr(ic, kk, 0)
            << " stability_freq=" << stability_freq_arr(ic, kk, 0)
            << " isotropy_ratio=" << isotropy_ratio_arr(ic, kk, 0)
            << " tk=" << eddy_coeff_arr(ic, kk, 0)
            << " tkh=" << heat_coeff_arr(ic, kk, 0)
            << " shear_production=" << shear_production_arr(ic, kk, 0)
            << " buoyancy_production=" << buoyancy_production_arr(ic, kk, 0)
            << " tkin_dissipation=" << tkin_dissipation_arr(ic, kk, 0)
            << " tke=" << tkin_state_arr(ic, kk, 0)
            << "\n"
            << "  w_moment=" << w_moment_arr(ic, kk, 0)
            << " w_virt_pot_temp_moment=" << w_virt_pot_temp_moment_arr(ic, kk, 0)
            << " shoc_cloud_frac=" << shoc_cloud_frac_arr(ic, kk, 0)
            << " shoc_condensate=" << shoc_condensate_arr(ic, kk, 0)
            << " shoc_condensate_var=" << shoc_condensate_var_arr(ic, kk, 0)
            << " shoc_condensation=" << shoc_condensation_arr(ic, kk, 0)
            << " condensate_evap=" << shoc_evaporation_arr(ic, kk, 0)
            << " w_condensate_moment=" << w_condensate_moment_arr(ic, kk, 0)
            << "\n"
            << "  thl_sec_lower=" << liq_pot_temp_moment_arr(ic, kk, 0)
            << " thl_sec_upper=" << liq_pot_temp_moment_arr(ic, kk + 1, 0)
            << " qw_sec_lower=" << qtot_moment_arr(ic, kk, 0)
            << " qw_sec_upper=" << qtot_moment_arr(ic, kk + 1, 0)
            << " qwthl_sec_lower=" << qtot_liq_pot_temp_moment_arr(ic, kk, 0)
            << " qwthl_sec_upper=" << qtot_liq_pot_temp_moment_arr(ic, kk + 1, 0)
            << " wthl_sec_lower=" << w_liq_pot_temp_moment_arr(ic, kk, 0)
            << " wthl_sec_upper=" << w_liq_pot_temp_moment_arr(ic, kk + 1, 0)
            << " wqw_sec_lower=" << w_qtot_moment_arr(ic, kk, 0)
            << " wqw_sec_upper=" << w_qtot_moment_arr(ic, kk + 1, 0)
            << " w3_lower=" << w_third_arr(ic, kk, 0)
            << " w3_upper=" << w_third_arr(ic, kk + 1, 0)
            << " uw_sec_lower=" << uw_moment_arr(ic, kk, 0)
            << " uw_sec_upper=" << uw_moment_arr(ic, kk + 1, 0)
            << " vw_sec_lower=" << vw_moment_arr(ic, kk, 0)
            << " vw_sec_upper=" << vw_moment_arr(ic, kk + 1, 0)
            << " wtke_sec_lower=" << w_tkin_moment_arr(ic, kk, 0)
            << " wtke_sec_upper=" << w_tkin_moment_arr(ic, kk + 1, 0)
            << "\n"
            << "  pot_temp_tendency=" << pot_temp_tendency_arr(ic, kk, 0)
            << " vapor_tendency=" << vapor_tendency_arr(ic, kk, 0)
            << " cloud_water_tendency=" << cloud_water_tendency_arr(ic, kk, 0)
            << " cloud_ice_tendency=" << cloud_ice_tendency_arr(ic, kk, 0)
            << " tkin_tendency=" << tkin_tendency_arr(ic, kk, 0)
            << " wind_u_tend=" << u_tendency_arr(ic, kk, 0)
            << " wind_v_tend=" << v_tendency_arr(ic, kk, 0)
            << "\n"
            << "  baseline pottemp=" << pot_temp_baseline_val
            << " liq_pot_temp=" << liq_pot_temp_baseline_val
            << " qv=" << vapor_baseline_val
            << " qc=" << cloud_water_baseline_val
            << " qi=" << cloud_ice_baseline_val
            << " ql=" << condensate_baseline
            << " qw=" << qtot_baseline
            << " tke=" << tkin_baseline_val
            << "\n"
            << "  updated  pottemp=" << pot_temp_new_val
            << " liq_pot_temp=" << liq_pot_temp_new_val
            << " qv=" << vapor_new_val
            << " qc=" << cloud_water_new_val
            << " qi=" << cloud_ice_new_val
            << " ql=" << condensate_new
            << " qw=" << qtot_new
            << " tke=" << tkin_state_arr(ic, kk, 0)
            << "\n"
            << "  deltas   dtheta=" << pot_temp_change
            << " dqv=" << vapor_mix_change
            << " dqc=" << liq_change
            << " dqi=" << ice_mix_change
            << " dql=" << delta_condensate
            << " dqw=" << delta_qtot
            << "\n"
            << "  tend_dt  pottemp=" << dt_pot_temp_tendency
            << " qv=" << dt_vapor_tendency
            << " qc=" << dt_cloud_water_tendency
            << " qi=" << dt_cloud_ice_tendency
            << " tke=" << dt_tkin_tendency
            << "\n"
            << "  consistency dtheta_minus_tenddt=" << (pot_temp_change - dt_pot_temp_tendency)
            << " dqv_minus_tenddt=" << (vapor_mix_change - dt_vapor_tendency)
            << " dqc_minus_tenddt=" << (liq_change - dt_cloud_water_tendency)
            << " dqi_minus_tenddt=" << (ice_mix_change - dt_cloud_ice_tendency)
            << "\n"
            << "  pdf_cloud shoc_condensate=" << shoc_condensate_arr(ic, kk, 0)
            << " shoc_cond_dt=" << condensation_increment
            << " shoc_evap_dt=" << evaporation_increment
            << " delta_condensate=" << delta_condensate
            << " delta_ql_minus_cond_minus_evap=" << (delta_condensate - (condensation_increment - evaporation_increment))
            << "\n"
            << "  surf_sensible_flux=" << surf_sensible_flux_arr(ic, 0, 0)
            << " surf_latent_flux=" << surf_latent_flux_arr(ic, 0, 0)
            << " surf_stress_u=" << sfc_tau_u_view(ic, 0, 0)
            << " surf_stress_v=" << sfc_tau_v_view(ic, 0, 0)
            << " rho_sfc_cell=" << cell_state_arr(i, j, k, ConsDensity_comp)
            << "\n";

        if (has_heat_flux) {
            msg << "  raw heat_flux_zface(i,j,klo)=" << heat_flux_host.const_array()(rep.i, rep.j, rep.k) << "\n";
        }
        if (has_moist_flux) {
            msg << "  raw vap_flux3(i,j,klo)=" << moist_flux_host.const_array()(rep.i, rep.j, rep.k) << "\n";
        }
        if (has_stress_xz) {
            msg << "  raw stress13_mf(i,j,klo)=" << stress_xz_host.const_array()(rep.i, rep.j, rep.k)
                << " raw stress13_mf(i+1,j,klo)=" << stress_xz_host.const_array()(rep.i + 1, rep.j, rep.k)
                << "\n";
        }
        if (has_stress_yz) {
            msg << "  raw stress23_mf(i,j,klo)=" << stress_yz_host.const_array()(rep.i, rep.j, rep.k)
                << " raw stress23_mf(i,j+1,klo)=" << stress_yz_host.const_array()(rep.i, rep.j + 1, rep.k)
                << "\n";
        }
        msg << "NATIVE_SHOC_BAD_COLUMN_END\n";
        amrex::AllPrint() << msg.str() << std::flush;
    }

    if (m_run_options.debug_faulty_column_abort) {
        amrex::Abort("Native LEGACY_CLOSURE_PBL debug_faulty_column abort: bad LEGACY_CLOSURE_PBL column detected before state update");
    }
}

void
ClosureDriver::emit_debug_summary (double dt) const
{
    BL_PROFILE("LEGACY_CLOSURE_PBL::emit_debug_summary");

    auto report_range = [] (const char* name, const MultiFab& mf, int comp) {
        amrex::Print() << "    " << std::setw(12) << std::left << name
                       << " min=" << mf.min(comp)
                       << " max=" << mf.max(comp) << "\n";
    };

    amrex::Print() << "LEGACY_CLOSURE_PBL debug summary:"
                   << " level=" << m_lev
                   << " call=" << m_advance_count
                   << " dt=" << dt
                   << " subgrid_transport_mode=" << subgrid_transport_mode_name(m_run_options.subgrid_transport_mode)
                   << " subgrid_momentum_mode=" << subgrid_momentum_mode_name(m_run_options.subgrid_momentum_mode)
                   << " state_update=on"
                   << "\n";
    log_shoc_debug_settings_once(m_run_options);

    report_range("Kmv", m_mixing_coeffs_cc, EddyCoeffIds::Viscosity_v);
    report_range("Khv", m_mixing_coeffs_cc, EddyCoeffIds::PotTemp_v);
    report_range("TurbEnergy_v", m_mixing_coeffs_cc, EddyCoeffIds::TurbEnergy_v);
    report_range("Q_v", m_mixing_coeffs_cc, EddyCoeffIds::Q_v);
    report_range("turbulence_on", m_mixing_coeffs_cc, EddyCoeffIds::MixingLength);
    report_range("bl_height", m_pbl_height_cc, 0);

    report_range("pot_temp_tendency_mut", m_theta_forcing_cc, 0);
    report_range("vapor_tendency", m_qv_forcing_cc, 0);
    report_range("cloud_water_tendency", m_qc_forcing_cc, 0);
    report_range("cloud_ice_tendency", m_qi_forcing_cc, 0);
    report_range("tkin_tendency", m_tke_forcing_cc, 0);
    report_range("wind_u_tend", m_u_forcing_fc, 0);
    report_range("wind_v_tend", m_v_forcing_fc, 0);
    report_range("w_moment", m_w_moment_cc, 0);
    report_range("liq_pot_temp_moment", m_thl_moment_cc, 0);
    report_range("qtot_moment", m_qw_moment_cc, 0);
    report_range("qtot_liq_pot_temp_moment", m_qwthl_moment_cc, 0);
    report_range("w_liq_pot_temp_moment", m_wthl_moment_cc, 0);
    report_range("w_qtot_moment", m_wqw_moment_cc, 0);
    report_range("w3", m_w_third_cc, 0);
    report_range("stability_freq", m_buoyancy_freq_cc, 0);
    report_range("isotropy_ratio", m_turb_isotropy_cc, 0);
    report_range("shear_production", m_tke_shear_source_cc, 0);
    report_range("buoyancy_production", m_tke_buoyancy_source_cc, 0);
    report_range("tkin_dissipation", m_tke_dissipation_cc, 0);
    report_range("mix_cloud_frac", m_cloud_cover_cc, 0);
    report_range("shoc_condensate", m_cloud_liquid_cc, 0);
    report_range("shoc_condensate_var", m_ql_moment_cc, 0);
    report_range("shoc_condensation", m_condensate_cc, 0);
    report_range("w_condensate_moment", m_wqls_moment_cc, 0);
    report_range("w_virt_pot_temp_moment", m_wthv_moment_cc, 0);

    if (m_heat_flux_ptr)  report_range("hfx3_in", *m_heat_flux_ptr, 0);
    if (m_moisture_flux_ptr)  report_range("qfx3_in", *m_moisture_flux_ptr, 0);
    if (m_stress_xz_ptr) report_range("tau13_in", *m_stress_xz_ptr, 0);
    if (m_stress_yz_ptr) report_range("tau23_in", *m_stress_yz_ptr, 0);
}
