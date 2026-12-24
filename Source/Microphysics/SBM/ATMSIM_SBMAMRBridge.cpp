#include "ATMSIM.H"
#include "ATMSIM_SBMAMRSeamLedger.H"
#include "ATMSIM_SBMAMRTime.H"
#include "ATMSIM_SBMAMRTransfer.H"
#include "ATMSIM_SBMCloudRainSplit.H"
#include "ATMSIM_SBMInventory.H"
#include "ATMSIM_SBMDomainFaces.H"
#include "ATMSIM_SBMRestart.H"
#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMSpectralDriver.H"
#include "ATMSIM_Utils.H"

#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace amrex;

namespace {

void drop_sbm_sync_window (atmsim_sbm::SBMAMRSeamLedger& seam_ledger,
                                const std::string& reason)
{
    std::string drop_reason_text;
    if (!seam_ledger.drop_pending_window(drop_reason_text)) {
        Abort("SBM rejected synchronization could not discard pending YA amounts: " +
              drop_reason_text + "; original failure: " + reason);
    }
}

}

void
ATMSIM::setup_sbm_domain_bcs ()
{
    if (!sbm_transport_obj) return;
    AMREX_ALWAYS_ASSERT(sbm_state_mgr != nullptr);
    const auto& layout = sbm_state_mgr->layout();
    const atmsim_sbm::SBMCloudRainSplit projection(layout);
    atmsim_sbm::SBMDomainFaceConfig config;
    bool basedensityweighted = false;
    for (int lev = 0; lev <= max_level; ++lev) {
        basedensityweighted = basedensityweighted || (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving);
    }
    for (OrientationIter oit; oit; ++oit) {
        const Orientation ori = oit();
        const int face = ori;
        const std::string name = atmsim_sbm::face_label(face);
        auto& kind = config.kind[static_cast<std::size_t>(face)];
        std::string reason;
        if (!atmsim_sbm::map_atmsim_boundary(physical_bc_kind[ori], kind, reason)) {
            Abort("SBM physical boundary " + name + " is not supported: " + reason);
        }
        config.diffusion[static_cast<std::size_t>(face)] =
            atmsim_sbm::map_atmsim_diffusion(physical_bc_kind[ori]);
        ParmParse prefixed_params(input_namespace + "." + name);
        ParmParse plain_params(name);
        ParmParse* face_params = prefixed_params.contains("sbm_inflow_z") ? &prefixed_params
                           : (plain_params.contains("sbm_inflow_z") ? &plain_params : nullptr);
        if (kind != atmsim_sbm::AdvectionFaceCondition::ImposedInflow) {
            if (face_params != nullptr) {
                Abort("SBM: " + name + ".sbm_inflow_z is set but " + name +
                      " is not an inflow boundary");
            }
            continue;
        }
        Real inflow_cloud_water = Real(-1.0);
        for (ParmParse* pp : {&prefixed_params, &plain_params}) {
            if (pp->contains("qc")) {
                Real value = Real(-1.0);
                pp->get("qc", value);
                inflow_cloud_water = std::max(inflow_cloud_water, value);
            }
        }
        if (inflow_cloud_water >= Real(0.0)) {
            Abort("SBM owns compact qc/qr: " + name + ".qc cannot define or override "
                  "a spectral inflow; give " + name + ".sbm_inflow_z instead");
        }
        if (face_params == nullptr) {
            Abort("SBM prescribed inflow at " + name + " requires " + name +
                  ".sbm_inflow_z with " + std::to_string(layout.ncomp()) +
                  " dry-air-relative values");
        }
        std::vector<Real> z;
        face_params->getarr("sbm_inflow_z", z);
        if (!atmsim_sbm::check_inflow_profile(layout, z, reason)) {
            Abort("SBM inflow spectrum " + name + ".sbm_inflow_z is not is_feasible: " + reason);
        }
        const auto compact = projection.apply(z);
        const int cloud_water_bc = conserved_to_bc_comp(solveConfig.humid_indices.qc);
        const int rain_water_bc = conserved_to_bc_comp(solveConfig.humid_indices.qr);
        if (basedensityweighted) {
            const int dir = ori.coordDir();
            const int t = (physical_bc_kind[ori] == ATMSIM_BC::throughflow) ? AtmSimBCType::ext_dir_flow_aware
                                                                        : AtmSimBCType::ext_dir_primitive;
            auto prescribe = [&] (int bc, Real value) {
                m_bc_input_flags[bc][ori] = 1;
                m_bc_fixed_vals[bc][ori] = value;
                if (ori.isLow()) { domain_bc_records[bc].setLo(dir, t); }
                else             { domain_bc_records[bc].setHi(dir, t); }
            };
            const bool any_given = [&] {
                for (int n = BoundaryFieldIds::RhoPotTemp_bc_comp; n < NBOUNDARY_max; ++n) {
                    if (m_bc_input_flags[n][ori]) { return true; }
                }
                return false;
            }();
            if (!any_given) {
                for (int n = BoundaryFieldIds::RhoTurbEnergy_bc_comp; n < NBOUNDARY_max; ++n) {
                    const int current_bc_kind = ori.isLow() ? domain_bc_records[n].lo(dir)
                                                     : domain_bc_records[n].hi(dir);
                    if (current_bc_kind == AtmSimBCType::ext_dir_from_input) { continue; }
                    prescribe(n, Real(0.0));
                }
            }
            prescribe(cloud_water_bc, compact.qc);
            prescribe(rain_water_bc, compact.qr);
        } else {
            const Real inflow_density = m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori];
            if (!(inflow_density > Real(0.0))) {
                Abort("SBM prescribed inflow at " + name + " requires " + name +
                      ".density > 0 to set its compact qc/qr boundary values");
            }
            m_bc_fixed_vals[cloud_water_bc][ori] = inflow_density * compact.qc;
            m_bc_fixed_vals[rain_water_bc][ori] = inflow_density * compact.qr;
        }
        config.inflow_heights[static_cast<std::size_t>(face)] = std::move(z);
    }
    std::string mixing_fail_text;
    if (!atmsim_sbm::validate_mixing_face_config(sbm_transport_obj->mixing_config(),
                                                      config, mixing_fail_text)) {
        Abort(mixing_fail_text);
    }
    sbm_transport_obj->bind_edge_config(config);
}

void
ATMSIM::populate_sbm_mixing_density (int lev, MultiFab& density)
{
    const MultiFab& S_new = vars_next[lev][Vars::cons];
    const IntVect ng(1);
    const double time = t_new[lev];
    density.define(S_new.boxArray(), S_new.DistributionMap(), RhoPotTemp_comp + 1, ng);
    density.setVal(Real(0.0));
    MultiFab::Copy(density, S_new, ConsDensity_comp, ConsDensity_comp, RhoPotTemp_comp + 1, 0);
    if (lev > 0) {
        const TimeSourceKind fine_time_select = pick_time_level(time, t_old[lev  ], t_new[lev  ]);
        const TimeSourceKind coarse_time_sel = pick_time_level(time, t_old[lev-1], t_new[lev-1]);
        const double tref = t_new[lev-1];
        const Vector<Real> ftime = {static_cast<Real>(t_old[lev  ] - tref),
                                    static_cast<Real>(t_new[lev  ] - tref)};
        const Vector<Real> ctime = {static_cast<Real>(t_old[lev-1] - tref),
                                    static_cast<Real>(t_new[lev-1] - tref)};
        const Vector<MultiFab*> fmf = pick_time_slices(fine_time_select, vars_prev[lev  ][Vars::cons],
                                                       vars_next[lev  ][Vars::cons]);
        const Vector<MultiFab*> cmf = pick_time_slices(coarse_time_sel, vars_prev[lev-1][Vars::cons],
                                                       vars_next[lev-1][Vars::cons]);
        MultiFab rho(S_new.boxArray(), S_new.DistributionMap(), 1, ng);
        PopulateTwoLevelCons(lev, rho, ng, static_cast<Real>(time - tref), cmf, ctime,
                               fmf, ftime, ConsDensity_comp, 0, 1, BoundaryFieldIds::state_bc);
        MultiFab::Copy(density, rho, 0, ConsDensity_comp, 1, ng);
    }
    MultiFab& xvel = vars_next[lev][Vars::xvel];
    MultiFab& yvel = vars_next[lev][Vars::yvel];
    MultiFab& zvel = vars_next[lev][Vars::zvel];
    if (m_plane_reader && !solveConfig.use_file_driven_bcs) {
        populate_from_boundary_planes(lev, {&density, &xvel, &yvel, &zvel}, time, true);
    }
    (*bcfuncs_cons[lev])(density, xvel, yvel, ConsDensity_comp, 1, ng, time, BoundaryFieldIds::state_bc, true);
}

std::vector<Real>
ATMSIM::sbm_total_inventory () const
{
    AMREX_ALWAYS_ASSERT(sbm_state_mgr != nullptr && sbm_transport_obj != nullptr);
    const int ncomp = sbm_state_mgr->layout().ncomp();
    std::vector<Real> inventory(static_cast<std::size_t>(ncomp), Real(0.0));
    for (int lev = 0; lev <= finest_level; ++lev) {
        const MultiFab& spectrum = sbm_state_mgr->new_state(lev);
        const BoxArray& level_layout = spectrum.boxArray();
        const DistributionMapping& level_mapping = spectrum.DistributionMap();
        MultiFab covered(level_layout, level_mapping, 1, 0);
        covered.setVal(Real(0.0));
        if (lev < finest_level) {
            const MultiFab& fine_bin_state = sbm_state_mgr->new_state(lev + 1);
            MultiFab fine_cover_mask(fine_bin_state.boxArray(),
                                   fine_bin_state.DistributionMap(), 1, 0);
            fine_cover_mask.setVal(Real(1.0));
            average_down(fine_cover_mask, covered, 0, 1, ref_ratio[lev]);
        }

        MultiFab leaf_weight_field(level_layout, level_mapping, 1, 0);
        const MultiFab& measure = sbm_transport_obj->level_cell_measure(lev);
        const Real cell_volume = geom[lev].CellSize(0) *
                                 geom[lev].CellSize(1) *
                                 geom[lev].CellSize(2);
        for (MFIter mfi(leaf_weight_field, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto omega = measure.const_array(mfi);
            const auto mask = covered.const_array(mfi);
            const auto out = leaf_weight_field.array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                out(i, j, k, 0) = cell_volume * omega(i, j, k, 0) *
                                  (Real(1.0) - mask(i, j, k, 0));
            });
        }
        for (int component = 0; component < ncomp; ++component) {
            inventory[static_cast<std::size_t>(component)] +=
                MultiFab::Dot(leaf_weight_field, 0, spectrum, component, 1, 0, true);
        }
    }
    ParallelAllReduce::Sum(inventory.data(), ncomp, ParallelContext::CommunicatorSub());
    return inventory;
}

void
ATMSIM::log_sbm_budget_ref ()
{
    if (!solveConfig.sbm_budget_audit) return;
    AMREX_ALWAYS_ASSERT(sbm_transport_obj != nullptr);
    sbm_budget_inv_ref = sbm_total_inventory();
    const auto& flux_tally = sbm_transport_obj->boundary_tally();
    const int ncomp = flux_tally.ncomp;
    sbm_budget_out_ref.assign(static_cast<std::size_t>(ncomp), 0.0);
    sbm_budget_gross_ref.assign(static_cast<std::size_t>(ncomp), 0.0);
    for (int component = 0; component < ncomp; ++component) {
        sbm_budget_out_ref[static_cast<std::size_t>(component)] =
            flux_tally.total_outflow(component);
        sbm_budget_gross_ref[static_cast<std::size_t>(component)] =
            flux_tally.total_throughput(component);
    }
    sbm_budget_term_ref = flux_tally.stage_term_mask;
    Print() << "SBM_BUDGET_REFERENCE step=" << istep[0] << " levels=" << finest_level + 1
            << " ncomp=" << ncomp << '\n';
}

void
ATMSIM::verify_sbm_budget (int nstep)
{
    if (!solveConfig.sbm_budget_audit || !sbm_transport_obj) return;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!sbm_budget_inv_ref.empty(),
        "SBM budget check has no reference inventory");
    const auto inventory = sbm_total_inventory();
    const auto& flux_tally = sbm_transport_obj->boundary_tally();
    const auto coarse_zone_count =
        static_cast<std::uint64_t>(sbm_state_mgr->new_state(0).boxArray().numPts());
    const auto fine_cells = finest_level >= 1
        ? static_cast<std::uint64_t>(sbm_state_mgr->new_state(1).boxArray().numPts())
        : std::uint64_t(0);
    const auto leaf_substeps = static_cast<std::uint64_t>(
        finest_level >= 1 ? std::max(1, nsubsteps[1]) : 1);
    const auto roundoff = atmsim_sbm::composite_mass_tolerance(
        coarse_zone_count, fine_cells, finest_level >= 1 ? ref_ratio[0] : IntVect(1),
        max_level >= 1, leaf_substeps,
        flux_tally.stage_term_mask - sbm_budget_term_ref);
    for (int component = 0; component < flux_tally.ncomp; ++component) {
        const auto c = static_cast<std::size_t>(component);
        const double reference = sbm_budget_inv_ref[c];
        const double current = inventory[c];
        const double outflow_sum = flux_tally.total_outflow(component);
        const double throughput_sum = flux_tally.total_throughput(component);
        const double outward = outflow_sum - sbm_budget_out_ref[c];
        const double magnitude_flux_sum = throughput_sum - sbm_budget_gross_ref[c];
        const double residual = current - reference + outward;
        const double bound = static_cast<double>(roundoff.roundoff_multiplier) *
            std::max(std::abs(reference) + std::abs(current) + magnitude_flux_sum,
                     static_cast<double>(std::numeric_limits<Real>::min()));
        Print().SetPrecision(17)
            << "SBM_BUDGET step=" << nstep + 1 << " component=" << component
            << " reference=" << reference << " inventory=" << current
            << " outward_transfer=" << outward << " gross_transfer=" << magnitude_flux_sum
            << " residual=" << residual << " bound=" << bound
            << " operation_tally=" << roundoff.operation_tally << '\n';
        if (!(std::abs(residual) <= bound)) {
            Abort("SBM composite inventory does not close against the boundary flux_tally "
                  "(component " + std::to_string(component) + ")");
        }
        sbm_budget_out_ref[c] = outflow_sum;
        sbm_budget_gross_ref[c] = throughput_sum;
    }
    sbm_budget_inv_ref = inventory;
    sbm_budget_term_ref = flux_tally.stage_term_mask;
}

void
ATMSIM::make_sbm_reflux_buffer (int lev)
{
    if (static_cast<int>(sbm_level_fluxregs.size()) <= lev) {
        sbm_level_fluxregs.resize(lev + 1);
    }
    if (sbm_level_fluxregs[lev] && sbm_level_fluxregs[lev]->has_unsettled_amount()) {
        Abort("SBM interface register was rebuilt with a pending reflux amount");
    }
    if (lev > 0) {
        if (solveConfig.coupling_mode == FeedbackMode::Feedback &&
            solveConfig.moist_physics_kind == MoistureScheme::SBM) {
            AMREX_ALWAYS_ASSERT(sbm_state_mgr != nullptr);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lev == 1,
                "SBM coarse/fine synchronization runs once per level-0 step and "
                "supports only the level-0/level-1 interface");
            sbm_level_fluxregs[lev] = std::make_unique<atmsim_sbm::SBMAMRSeamLedger>();
            sbm_level_fluxregs[lev]->define(
                grids[lev], grids[lev-1], dmap[lev], dmap[lev-1], geom[lev],
                geom[lev-1], ref_ratio[lev-1], lev,
                sbm_state_mgr->layout().ncomp());
        } else {
            sbm_level_fluxregs[lev].reset();
        }
        attach_sbm_flux_registers(lev - 1);
    }
    attach_sbm_flux_registers(lev);
}

void
ATMSIM::attach_sbm_flux_registers (int lev)
{
    if (!sbm_transport_obj || lev < 0 || lev >= sbm_transport_obj->nlevels() ||
        !sbm_transport_obj->is_defined(lev)) {
        return;
    }
    atmsim_sbm::SBMAMRSeamLedger* as_fine = nullptr;
    atmsim_sbm::SBMAMRSeamLedger* coarse_side_ledger = nullptr;
    if (lev < static_cast<int>(sbm_level_fluxregs.size())) {
        as_fine = sbm_level_fluxregs[lev].get();
    }
    if (lev + 1 < static_cast<int>(sbm_level_fluxregs.size())) {
        coarse_side_ledger = sbm_level_fluxregs[lev + 1].get();
    }
    sbm_transport_obj->bind_amr_flux_registers(lev, coarse_side_ledger, as_fine);
}

void
ATMSIM::populate_sbm_level_from_coarse (int lev, Real time, const BoxArray& ba,
                                 const DistributionMapping& dm)
{
    AMREX_ALWAYS_ASSERT(sbm_state_mgr != nullptr &&
                        sbm_transport_obj != nullptr && lev > 0);
    const double fine_clock = t_new[lev - 1];
    AMREX_ALWAYS_ASSERT(std::abs(static_cast<double>(time) - fine_clock) <=
                        16.0 * std::numeric_limits<Real>::epsilon() *
                            std::max(1.0, std::abs(fine_clock)));
    sbm_state_mgr->define(lev, ba, dm, fine_clock);
    sbm_transport_obj->define(lev, ba, dm);
    attach_sbm_flux_registers(lev);
    attach_sbm_flux_registers(lev - 1);
    AMREX_ALWAYS_ASSERT(jacobian_cc[lev] != nullptr &&
                        mapfac[lev][MapFactorField::m_x] != nullptr &&
                        mapfac[lev][MapFactorField::m_y] != nullptr);
    std::string diagnostic;
    if (!sbm_transport_obj->recompute_level_measure(
            lev, *jacobian_cc[lev], *mapfac[lev][MapFactorField::m_x],
            *mapfac[lev][MapFactorField::m_y], diagnostic)) {
        Abort("SBM fine-level mapped measure: " + diagnostic);
    }
    AMREX_ALWAYS_ASSERT(sbm_transport_obj->is_measure_built(lev - 1));
    const double coarse_clock = sbm_state_mgr->new_time(lev - 1);
    if (!atmsim_sbm::sem_time_match(coarse_clock, fine_clock, dt[lev - 1])) {
        Abort("SBM fine-level initialization: the coarse spectrum and host "
              "state times differ");
    }
    const auto& coarse_cell_weight = sbm_transport_obj->level_cell_measure(lev - 1);
    const auto& fine_cell_weight = sbm_transport_obj->level_cell_measure(lev);
    const auto& coarse_bin_state = sbm_state_mgr->new_state(lev - 1);
    const auto& fine_bin_target = sbm_state_mgr->new_state(lev);
    atmsim_sbm::SBMAMRLevelView coarse_window{
        &coarse_bin_state, coarse_clock,
        &vars_next[lev - 1][Vars::cons], ConsDensity_comp, coarse_clock,
        &coarse_cell_weight, 0, coarse_clock};
    atmsim_sbm::SBMAMRLevelView fine_window{
        &fine_bin_target, fine_clock,
        &vars_next[lev][Vars::cons], ConsDensity_comp, fine_clock,
        &fine_cell_weight, 0, fine_clock};
    MultiFab candidate(ba, dm, sbm_state_mgr->layout().ncomp(), 0);
    if (!atmsim_sbm::RefineCarrierRelativeSpectrumExclusive(
            sbm_state_mgr->layout(), coarse_window, fine_window,
            geom[lev - 1], geom[lev], ref_ratio[lev - 1], lev,
            candidate, diagnostic, sbm_transport_obj->groups_per_chunk_cap(), false,
            &sbm_transport_obj->intake_gate())) {
        Abort("SBM fine-level carrier_fields-relative initialization: " + diagnostic);
    }
    if (!sbm_state_mgr->commit_synced_state(
            lev, candidate, fine_clock, diagnostic)) {
        Abort("SBM fine-level candidate publication: " + diagnostic);
    }
    sbm_state_mgr->fill_core_from_state(
        lev, vars_next[lev][Vars::cons], solveConfig.humid_indices.qc,
        solveConfig.humid_indices.qr);
}

void
ATMSIM::rebuild_sbm_level (int lev, Real time, const BoxArray& ba,
                       const DistributionMapping& dm)
{
    AMREX_ALWAYS_ASSERT(sbm_state_mgr != nullptr && sbm_transport_obj != nullptr);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lev > 0,
        "SBM regrid supports remaking refined levels only");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        sbm_state_mgr->is_defined(lev) && sbm_state_mgr->new_is_ready(lev) &&
        !sbm_state_mgr->step_in_progress(lev),
        "SBM regrid requires a synchronized accepted spectrum on the remade level");
    AMREX_ALWAYS_ASSERT(jacobian_cc[lev] != nullptr &&
                        mapfac[lev][MapFactorField::m_x] != nullptr &&
                        mapfac[lev][MapFactorField::m_y] != nullptr);
    const auto& layout = sbm_state_mgr->layout();
    const int ncomp = layout.ncomp();
    const double remesh_clock = t_new[lev];
    AMREX_ALWAYS_ASSERT(std::abs(static_cast<double>(time) - remesh_clock) <=
                        16.0 * std::numeric_limits<Real>::epsilon() *
                            std::max(1.0, std::abs(remesh_clock)));
    if (!atmsim_sbm::times_within_step(sbm_state_mgr->new_time(lev), remesh_clock,
                                     dt[lev])) {
        Abort("SBM regrid: the remade level's accepted spectrum is not at the regrid instant");
    }
    const double coarse_clock = sbm_state_mgr->new_time(lev - 1);
    if (!atmsim_sbm::times_within_step(coarse_clock, remesh_clock, dt[lev - 1]) ||
        !sbm_transport_obj->is_measure_built(lev - 1)) {
        Abort("SBM regrid: the coarse spectrum is not synchronized at the regrid instant");
    }

    const MultiFab& retained = sbm_state_mgr->new_state(lev);
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    const auto pre_regrid_totals = sbm_qual_total_inventory();
    const auto counts = atmsim_sbm::TallyReboxCells(retained.boxArray(), ba);
    std::vector<std::uint64_t> memory_by_phase(4, 0);
    memory_by_phase[0] = static_cast<std::uint64_t>(TotalBytesAllocatedInFabs());
#endif
    std::string diagnostic;
    sbm_transport_obj->destroy(lev);
    sbm_transport_obj->define(lev, ba, dm);
    if (!sbm_transport_obj->recompute_level_measure(
            lev, *jacobian_cc[lev], *mapfac[lev][MapFactorField::m_x],
            *mapfac[lev][MapFactorField::m_y], diagnostic)) {
        Abort("SBM regrid mapped measure: " + diagnostic);
    }
    MultiFab candidate(ba, dm, ncomp, retained.nGrowVect());
    candidate.setVal(Real(0.0));
    {
        atmsim_sbm::SBMTransferMemoryLedger alloc_tally;

        const MultiFab* kept_source = &retained;
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
        MultiFab poisoned_retained;
        if (solveConfig.sbm_amr_check_regrid_reject_fault &&
            counts.retained > 0) {
            poisoned_retained.define(retained.boxArray(), retained.DistributionMap(),
                                    ncomp, 0);
            MultiFab::Copy(poisoned_retained, retained, 0, 0, ncomp, 0);
            for (int box = 0; box < ba.size(); ++box) {
                const auto overlaps = retained.boxArray().intersections(ba[box]);
                if (!overlaps.empty()) {
                    const IntVect cell = overlaps.front().second.smallEnd();
                    poisoned_retained.setVal(Real(-1.0), Box(cell, cell), 0, 1, 0);
                    break;
                }
            }
            kept_source = &poisoned_retained;
        }
#endif
        const atmsim_sbm::SBMAMRLevelView coarse_window{
            &sbm_state_mgr->new_state(lev - 1), remesh_clock,
            &vars_next[lev - 1][Vars::cons], ConsDensity_comp, remesh_clock,
            &sbm_transport_obj->level_cell_measure(lev - 1), 0, remesh_clock};
        if (!atmsim_sbm::RemapReboxedSpectrumExclusive(
                layout, coarse_window, *kept_source,
                vars_next[lev][Vars::cons], ConsDensity_comp,
                sbm_transport_obj->level_cell_measure(lev), 0,
                remesh_clock, geom[lev - 1], geom[lev], ref_ratio[lev - 1],
                lev, candidate, diagnostic,
                sbm_transport_obj->groups_per_chunk_cap(),
                &sbm_transport_obj->intake_gate(), &sbm_transport_obj->intake_gate(), &alloc_tally)) {
            Abort("SBM regrid candidate rejected before publication: " + diagnostic);
        }
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
        memory_by_phase[1] = alloc_tally.high_water_bytes;
#endif
        if (!sbm_state_mgr->can_swap_level(lev, candidate, remesh_clock,
                                                  diagnostic)) {
            Abort("SBM regrid candidate could not replace the level: " + diagnostic);
        }
    }
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    memory_by_phase[2] = static_cast<std::uint64_t>(TotalBytesAllocatedInFabs());
#endif

    sbm_state_mgr->swap_level(lev, std::move(candidate), remesh_clock);
    attach_sbm_flux_registers(lev);
    attach_sbm_flux_registers(lev - 1);
    if (lev < finest_level) { attach_sbm_flux_registers(lev + 1); }
    sbm_state_mgr->fill_core_from_state(
        lev, vars_next[lev][Vars::cons], solveConfig.humid_indices.qc,
        solveConfig.humid_indices.qr);
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    memory_by_phase[3] = static_cast<std::uint64_t>(TotalBytesAllocatedInFabs());
    sbm_qual_verify_regrid(lev, counts.cells, counts.retained,
                                   counts.prolong_count, counts.released,
                                   pre_regrid_totals, memory_by_phase);
#endif
}

void
ATMSIM::sbm_sync_levels (int nstep)
{
    AMREX_ALWAYS_ASSERT(sbm_state_mgr != nullptr && sbm_transport_obj != nullptr);
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    Real verify_correction_max = Real(0.0);
    std::uint64_t verify_flux_calls = 0;
    std::uint64_t verify_flux_syncs = 0;
#else
    amrex::ignore_unused(nstep);
#endif
    const auto& layout = sbm_state_mgr->layout();
    for (int lev = finest_level - 1; lev >= 0; --lev) {
        const int iface_fine_level = lev + 1;
        if (iface_fine_level >= static_cast<int>(sbm_level_fluxregs.size()) ||
            !sbm_level_fluxregs[iface_fine_level] ||
            !sbm_transport_obj->is_measure_built(lev) ||
            !sbm_transport_obj->is_measure_built(lev + 1)) {
            Abort("SBM AMR synchronization is missing its interface register or static measure");
        }
        auto& seam_ledger = *sbm_level_fluxregs[iface_fine_level];
        const double coarse_clock = sbm_state_mgr->new_time(lev);
        const double fine_clock = sbm_state_mgr->new_time(lev + 1);
        const double window_min_dt = seam_ledger.smallest_fine_step();
        if (!atmsim_sbm::sem_time_match(coarse_clock, t_new[lev], window_min_dt) ||
            !atmsim_sbm::sem_time_match(fine_clock, t_new[lev + 1], window_min_dt)) {
            drop_sbm_sync_window(seam_ledger,
                "SBM spectral and host state times differ");
            Abort("SBM synchronization: the spectral and host state times differ");
        }
        const auto& coarse_cell_weight = sbm_transport_obj->level_cell_measure(lev);
        const auto& fine_cell_weight = sbm_transport_obj->level_cell_measure(lev + 1);
        atmsim_sbm::SBMAMRLevelView coarse_window{
            &sbm_state_mgr->new_state(lev), coarse_clock,
            &vars_next[lev][Vars::cons], ConsDensity_comp, coarse_clock,
            &coarse_cell_weight, 0, coarse_clock};
        atmsim_sbm::SBMAMRLevelView fine_window{
            &sbm_state_mgr->new_state(lev + 1), fine_clock,
            &vars_next[lev + 1][Vars::cons], ConsDensity_comp, fine_clock,
            &fine_cell_weight, 0, fine_clock};
        MultiFab candidate(grids[lev], dmap[lev], layout.ncomp(), 0);
        const MultiFab& covered = seam_ledger.shadowed_coarse_mask();
        std::string diagnostic;
        if (!atmsim_sbm::CoarsenMappedSpectrumExclusive(
                layout, fine_window, coarse_window, ref_ratio[lev], lev,
                candidate, diagnostic, sbm_transport_obj->groups_per_chunk_cap(),
                false, &sbm_transport_obj->intake_gate(), nullptr,
                window_min_dt, &covered)) {
            drop_sbm_sync_window(seam_ledger, diagnostic);
            Abort("SBM mapped coarse restriction rejected: " + diagnostic);
        }

        const auto& chunks = sbm_transport_obj->chunks();
        const int widest_chunk_span = sbm_transport_obj->widest_chunk_span();
        if (widest_chunk_span <= 0) {
            drop_sbm_sync_window(seam_ledger,
                "SBM interface has no complete constraint-group chunks");
            Abort("SBM interface has no complete constraint-group chunks");
        }
        MultiFab correction(grids[lev], dmap[lev], widest_chunk_span, 0);
        MultiFab correction_bad_mask(grids[lev], dmap[lev], 1, 0);
        correction_bad_mask.setVal(Real(0.0));
        for (const auto& chunk : chunks) {
            std::vector<int> flush_components = chunk.components;
            std::sort(flush_components.begin(), flush_components.end());
            correction.setVal(Real(0.0));
            if (!seam_ledger.flush_components(
                    correction, flush_components, diagnostic)) {
                drop_sbm_sync_window(seam_ledger, diagnostic);
                Abort("SBM YA mapped correction rejected: " + diagnostic);
            }
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
            verify_correction_max = std::max(
                verify_correction_max,
                correction.norm0(0, widest_chunk_span, IntVect(0), false));
#endif
            if (!atmsim_sbm::ApplyMappedSeamCorrectionChunk(
                candidate, correction, coarse_cell_weight, covered,
                flush_components, correction_bad_mask, diagnostic)) {
                drop_sbm_sync_window(seam_ledger, diagnostic);
                Abort("SBM YA correction layout rejected: " + diagnostic);
            }
        }
        if (!atmsim_sbm::MappedSeamCorrectionMaskIsValid(
                correction_bad_mask, diagnostic)) {
            drop_sbm_sync_window(seam_ledger, diagnostic);
            Abort("SBM localized YA correction rejected: " + diagnostic);
        }
        if (!sbm_transport_obj->intake_gate().is_feasible(
                candidate, lev, diagnostic)) {
            drop_sbm_sync_window(seam_ledger, diagnostic);
            Abort("SBM refluxed coarse candidate rejected before publication: " +
                  diagnostic);
        }
        if (!sbm_state_mgr->can_commit_synced_state(
                lev, candidate, coarse_clock, diagnostic)) {
            drop_sbm_sync_window(seam_ledger, diagnostic);
            Abort("SBM refluxed coarse state could not be published: " + diagnostic);
        }
        if (!seam_ledger.probe_commit_pending(diagnostic)) {
            drop_sbm_sync_window(seam_ledger, diagnostic);
            Abort("SBM refluxed coarse candidate could not consume its pending amount: " +
                  diagnostic);
        }
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
        verify_flux_calls += seam_ledger.flux_call_tally();
        verify_flux_syncs += seam_ledger.flux_sync_tally();
#endif
        if (!seam_ledger.commit_pending_amount(diagnostic)) {
            drop_sbm_sync_window(seam_ledger, diagnostic);
            Abort("SBM admitted coarse candidate could not consume its pending amount: " +
                  diagnostic);
        }
        sbm_state_mgr->publish_synced_state(lev, candidate);
        sbm_state_mgr->fill_core_from_state(
            lev, vars_next[lev][Vars::cons], solveConfig.humid_indices.qc,
            solveConfig.humid_indices.qr);
    }
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    sbm_qual_verify_step(nstep, verify_correction_max,
                                 verify_flux_calls,
                                 verify_flux_syncs);
#endif
}
