#ifndef ATMSIM_MYNNEDMF_STATE_H_
#define ATMSIM_MYNNEDMF_STATE_H_


#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_String.H>

#include "ATMSIM_PblEddyMfColumn.H"

namespace twohalf_edmf {

struct StateSlot {
    enum { el = 0, sh, sm, tsq, qsq, cov, bl_cloud_qc, bl_cloud_qi, pbl_cloud_fraction, NumComps };
};

struct ColumnSlot {
    enum { bl_height = 0, k_bltop, inv_obuk, max_mass_flux, top_idx, ztop_val, max_plume_width, initialized, NumComps };
};

struct DiagComp {
    enum { diff_mom = 0, diff_heat, updraft_frac, updraft_w, massflux_qt, massflux_thl, massflux_qc,
           uw, vw, vert_flux_thl, wqv, NumComps };
};

class PblStateStore
{
public:
    PblStateStore (int lev, SaturationFormula saturation_formula)
        : m_lev(lev)
    {
        amrex::ParmParse pp("sim.twohalf_edmf");

        std::string air_state = "sim";
        pp.query("air_state", air_state);
        air_state = amrex::toLower(air_state);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(air_state == "sim" || air_state == "mesoref",
                                         "sim.twohalf_edmf.air_state must be sim or mesoref");
        m_mcoef.air_state = (air_state == "mesoref") ? PblEddyMfThermo::MESO : PblEddyMfThermo::ATMSIM;
        m_mcoef.saturation_formula = saturation_formula;
        if (m_mcoef.air_state == PblEddyMfThermo::ATMSIM) { m_mcoef.use_atmsim_values(); }
        m_mcoef.meso_tropopause_fallback = false;

        pp.query("closure",    m_closure_options.closure);
        pp.query("length_scale_mode",  m_closure_options.length_scale_mode);
        pp.query("cloud_pdf_mode",   m_closure_options.cloud_pdf_mode);
        pp.query("mass_flux_enable",       m_closure_options.mass_flux_enable);
        pp.query("mass_flux_momentum",   m_closure_options.mass_flux_momentum);
        pp.query("mass_flux_tke",   m_closure_options.mass_flux_tke);
        m_closure_options.scalar_mixing_mode = 1;
        pp.query("scalar_mixing_mode", m_closure_options.scalar_mixing_mode);
        pp.query("tracer_mix_on", m_tracer_mixing);
        pp.query("cloud_mix_mode",   m_closure_options.cloud_mix_mode);
        pp.query("total_water_mixing",      m_closure_options.total_water_mixing);
        pp.query("keep_bl_clouds",  m_closure_options.keep_bl_clouds);
        pp.query("top_down_mix_mode",    m_closure_options.top_down_mix_mode);
        pp.query("resolution_adaptive", m_closure_options.resolution_adaptive);
        pp.query("columns_per_chunk_max", m_chunk_column_limit);
        pp.query("diagnostics", m_diag_enabled);
        pp.query("v", m_verbose);

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_closure_options.closure == amrex::Real(2.5) ||
                                         m_closure_options.closure == amrex::Real(2.6) ||
                                         m_closure_options.closure == amrex::Real(3.0),
                                         "sim.twohalf_edmf.closure must be 2.5, 2.6 or 3.0");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_closure_options.length_scale_mode >= 0 && m_closure_options.length_scale_mode <= 2,
                                         "sim.twohalf_edmf.length_scale_mode must be 0, 1 or 2");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_closure_options.cloud_pdf_mode >= -2 && m_closure_options.cloud_pdf_mode <= 2,
                                         "sim.twohalf_edmf.cloud_pdf_mode must be between -2 and 2");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_closure_options.mass_flux_enable == 0 || m_closure_options.mass_flux_enable == 1,
                                         "sim.twohalf_edmf.mass_flux_enable must be 0 or 1 (DMP mass flux)");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_chunk_column_limit > 0,
                                         "sim.twohalf_edmf.columns_per_chunk_max must be positive");
    }

    void allocate_if_needed (const amrex::BoxArray& ba, const amrex::DistributionMapping& dm)
    {
        if (m_state_store.ok() && m_state_store.boxArray() == ba && m_state_store.DistributionMap() == dm) {
            return;
        }
        amrex::MultiFab state(ba, dm, StateSlot::NumComps, 0);
        amrex::BoxList bl2d = ba.boxList();
        for (auto& b : bl2d) { b.setRange(2, 0); }
        amrex::MultiFab columns(amrex::BoxArray(std::move(bl2d)), dm, ColumnSlot::NumComps, 0);
        amrex::MultiFab new_exchange(ba, dm, 2, 0);
        state.setVal(0.0);
        columns.setVal(0.0);
        new_exchange.setVal(0.0);
        if (m_state_store.ok()) {
            state.ParallelCopy(m_state_store, 0, 0, StateSlot::NumComps);
            columns.ParallelCopy(m_column_layout, 0, 0, ColumnSlot::NumComps);
            new_exchange.ParallelCopy(m_vert_buffer, 0, 0, 2);
        }
        m_state_store   = std::move(state);
        m_column_layout = std::move(columns);
        m_vert_buffer    = std::move(new_exchange);
        if (m_diag_enabled) {
            m_diagnostic_values.define(ba, dm, DiagComp::NumComps, 0);
            m_diagnostic_values.setVal(0.0);
        }
    }

    void clear ()
    {
        m_state_store.clear();
        m_column_layout.clear();
        m_vert_buffer.clear();
        m_diagnostic_values.clear();
    }

    [[nodiscard]] bool initialized () const { return m_state_store.ok(); }

    void restore (const amrex::BoxArray& ba, const amrex::DistributionMapping& dm,
                  const amrex::MultiFab& saved_state, const amrex::MultiFab& saved_columns)
    {
        const bool has_init_flag = saved_columns.nComp() == ColumnSlot::NumComps;
        AMREX_ALWAYS_ASSERT(saved_state.nComp() == StateSlot::NumComps &&
                            (has_init_flag || saved_columns.nComp() == ColumnSlot::NumComps - 1));
        clear();
        allocate_if_needed(ba, dm);
        m_state_store.ParallelCopy(saved_state, 0, 0, StateSlot::NumComps);
        m_column_layout.ParallelCopy(saved_columns, 0, 0, saved_columns.nComp());
        if (!has_init_flag) { m_column_layout.setVal(1.0, ColumnSlot::initialized, 1); }
    }

    [[nodiscard]] int level () const { return m_lev; }
    [[nodiscard]] const PblEddyMfOptions& options () const { return m_closure_options; }
    [[nodiscard]] const PblEddyMfConstants& constants () const { return m_mcoef; }
    [[nodiscard]] int columns_per_chunk_max () const { return m_chunk_column_limit; }
    [[nodiscard]] bool diagnostics_enabled () const { return m_diag_enabled; }
    [[nodiscard]] int verbose () const { return m_verbose; }
    [[nodiscard]] bool tracer_mix_on () const { return m_tracer_mixing; }

    amrex::MultiFab& state () { return m_state_store; }
    amrex::MultiFab& columns () { return m_column_layout; }
    amrex::MultiFab* diagnostics () { return m_diag_enabled ? &m_diagnostic_values : nullptr; }

    amrex::MultiFab& vertical_mixing_coef () { return m_vert_buffer; }

    int m_lev;
    PblEddyMfOptions m_closure_options;
    PblEddyMfConstants m_mcoef;
#ifdef AMREX_USE_GPU
    int m_chunk_column_limit = 4096;
#else
    int m_chunk_column_limit = 256;
#endif
    bool m_diag_enabled = false;
    int m_verbose = 0;
    bool m_tracer_mixing = true;

    amrex::MultiFab m_state_store;
    amrex::MultiFab m_column_layout;
    amrex::MultiFab m_diagnostic_values;
    amrex::MultiFab m_vert_buffer;
};

}

#endif
