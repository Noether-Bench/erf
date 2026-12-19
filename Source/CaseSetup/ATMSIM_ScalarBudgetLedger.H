#ifndef ATMSIM_SCALAR_BUDGET_LEDGER_H_
#define ATMSIM_SCALAR_BUDGET_LEDGER_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AtmSim_IndexMap.H>

#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>

class ScalarBudgetLedger
{
public:
    enum Scalar : int { MassTheta = 0, VaporDensity = 1, CloudDensity = 2, ScalarCount = 3 };
    static constexpr int FaceCount = 2 * AMREX_SPACEDIM;

    explicit ScalarBudgetLedger (int interval) : m_budget_period(interval) {}

    bool enabled () const noexcept { return m_budget_period > 0; }

    static const char* row_verdict (Scalar scalar, bool condensate_present, bool closes) noexcept
    {
        if (condensate_present && scalar == MassTheta) { return "UNSUPPORTED_SOURCE"; }
        return closes ? "PASS" : "FAIL";
    }

    bool due (int step) const noexcept {
        return enabled() && step > 0 && (step % m_budget_period == 0);
    }

    void set_baseline_state (const amrex::MultiFab& cons,
                            const amrex::Geometry& geom,
                            int step = 0,
                            double time = 0.0)
    {
        if (m_baseline_set) { return; }
        const amrex::Real volume = geom.CellSize(0) * geom.CellSize(1) * geom.CellSize(2);
        for (int s = 0; s < ScalarCount; ++s) {
            const int comp = (s == MassTheta) ? RhoPotTemp_comp : RhoMoist1_comp + (s-1);
            m_baseline_state[s] = (!((comp < cons.nComp())) ? (amrex::Real(0.0)) : (cons.sum(comp, true) * volume));
        }
        m_period_start_step = step;
        m_period_start_time = time;
        m_baseline_set = true;
    }

    void record_stage_flux (int scalar, int nrk, amrex::Real dt,
                        const amrex::MultiFab& xflux,
                        const amrex::MultiFab& yflux,
                        const amrex::MultiFab& zflux,
                        const amrex::Geometry& geom,
                        int flux_evaluator = 0,
                        bool use_trapezoid_rule = true)
    {
        if (!enabled() || scalar < 0 || scalar >= ScalarCount) { return; }
        std::array<amrex::Real, FaceCount> current{};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            amrex::Box low = geom.Domain();
            amrex::Box high = low;
            low.surroundingNodes(d);
            high.surroundingNodes(d);
            low.setSmall(d, geom.Domain().smallEnd(d));
            low.setBig(d, geom.Domain().smallEnd(d));
            high.setSmall(d, geom.Domain().bigEnd(d)+1);
            high.setBig(d, geom.Domain().bigEnd(d)+1);
            const amrex::MultiFab* flux = (d == 0) ? &xflux : ((d == 1) ? &yflux : &zflux);
            const amrex::Real area = (d == 0) ? geom.CellSize(1)*geom.CellSize(2) :
                                     ((!((d == 1)) ? (geom.CellSize(0)*geom.CellSize(1)) : (geom.CellSize(0)*geom.CellSize(2))));
            current[2*d]   = flux->sum(low, flux_evaluator, true) * area * dt;
            current[2*d+1] = flux->sum(high, flux_evaluator, true) * area * dt;
        }

        if (!use_trapezoid_rule) {
            if (nrk == 1) {
                for (int face = 0; face < FaceCount; ++face) {
                    m_accumulated_faces[scalar][face] += current[face];
                }
            }
            m_has_first_stage[scalar] = false;
        } else if (nrk == 0) {
            m_first_stage_faces[scalar] = current;
            m_has_first_stage[scalar] = true;
        } else if (nrk == 1 && m_has_first_stage[scalar]) {
            for (int face = 0; face < FaceCount; ++face) {
                m_accumulated_faces[scalar][face] +=
                    amrex::Real(0.5) * (m_first_stage_faces[scalar][face] + current[face]);
            }
            m_has_first_stage[scalar] = false;
        }
    }

    std::array<amrex::Real, ScalarCount>
    state_totals (const amrex::MultiFab& cons,
                     const amrex::Geometry& geom) const
    {
        const amrex::Real volume = geom.CellSize(0) * geom.CellSize(1) * geom.CellSize(2);
        std::array<amrex::Real, ScalarCount> result{};
        result[MassTheta] = cons.sum(RhoPotTemp_comp, true) * volume;
        result[VaporDensity] = (RhoMoist1_comp < cons.nComp()) ? cons.sum(RhoMoist1_comp, true) * volume : amrex::Real(0.0);
        result[CloudDensity] = (RhoMoist2_comp < cons.nComp()) ? cons.sum(RhoMoist2_comp, true) * volume : amrex::Real(0.0);
        return result;
    }

    void record_micro_increment (const std::array<amrex::Real, ScalarCount>& before,
                                 const std::array<amrex::Real, ScalarCount>& after)
    {
        for (int s = 0; s < ScalarCount; ++s) {
            m_micro_increment[s] += after[s] - before[s];
        }
    }

    void report (int step, double time, const amrex::MultiFab& cons,
                 const amrex::Geometry& geom, bool condensate_present)
    {
        if (!due(step) || !m_baseline_set) { return; }
        const auto current = state_totals(cons, geom);
        std::array<amrex::Real, ScalarCount*FaceCount + ScalarCount*3> packed{};
        int index = 0;
        for (int s = 0; s < ScalarCount; ++s) {
            for (int f = 0; f < FaceCount; ++f) { packed[index++] = m_accumulated_faces[s][f]; }
        }
        for (int s = 0; s < ScalarCount; ++s) { packed[index++] = m_baseline_state[s]; }
        for (int s = 0; s < ScalarCount; ++s) { packed[index++] = current[s]; }
        for (int s = 0; s < ScalarCount; ++s) { packed[index++] = m_micro_increment[s]; }
        amrex::ParallelDescriptor::ReduceRealSum(packed.data(), static_cast<int>(packed.size()));

        std::array<std::array<amrex::Real, FaceCount>, ScalarCount> reduced_faces{};
        index = 0;
        for (int s = 0; s < ScalarCount; ++s) {
            for (int f = 0; f < FaceCount; ++f) { reduced_faces[s][f] = packed[index++]; }
        }
        std::array<amrex::Real, ScalarCount> initial{};
        std::array<amrex::Real, ScalarCount> reduced_current{};
        index = ScalarCount*FaceCount;
        for (int s = 0; s < ScalarCount; ++s) { initial[s] = packed[index++]; }
        for (int s = 0; s < ScalarCount; ++s) { reduced_current[s] = packed[index++]; }
        std::array<amrex::Real, ScalarCount> reduced_micro{};
        for (int s = 0; s < ScalarCount; ++s) { reduced_micro[s] = packed[index++]; }

        if (amrex::ParallelDescriptor::IOProcessor()) {
            std::ofstream out("chamber_budget_tracker.dat", std::ios::app);
            if (out.tellp() == std::streampos(0)) {
                out << "# start_step start_time finish_step end_time scalar units "
                       "xlo xhi ylo yhi zlo zhi net_boundary volume_change "
                       "internal_source residual tolerance status\n";
            }
            out << std::setprecision(17);
            const char* names[ScalarCount] = {"massTheta", "water_vapor", "cloud_water"};
            const char* units[ScalarCount] = {"conserved_scalar", "mixing_ratio_density", "mixing_ratio_density"};
            for (int s = 0; s < ScalarCount; ++s) {
                std::array<amrex::Real, FaceCount> faces = reduced_faces[s];
                amrex::Real net = faces[0] - faces[1] + faces[2] - faces[3] + faces[4] - faces[5];
                const amrex::Real change = reduced_current[s] - initial[s];
                const amrex::Real internal = reduced_micro[s];
            const amrex::Real residual = change - net - internal;
            const amrex::Real scale = std::max({amrex::Real(1.0),
                    std::abs(initial[s]), std::abs(reduced_current[s]),
                    std::abs(net), std::abs(internal)});
                const amrex::Real cells_plus_faces =
                    static_cast<amrex::Real>(geom.Domain().numPts()) +
                    static_cast<amrex::Real>(FaceCount);
                amrex::Real face_flux_scale = amrex::Real(0.0);
                for (const auto value : faces) { face_flux_scale += std::abs(value); }
                const amrex::Real tolerance = amrex::Real(128.0) *
                    std::numeric_limits<amrex::Real>::epsilon() *
                    (cells_plus_faces * scale + face_flux_scale + std::abs(internal));
                const bool status = std::abs(residual) <= tolerance;
                const char* verdict_text = row_verdict(
                    static_cast<Scalar>(s), condensate_present, status);
                out << m_period_start_step << ' ' << m_period_start_time << ' '
                    << step << ' ' << time << ' ' << names[s] << ' ' << units[s];
                for (const auto value : faces) { out << ' ' << value; }
                out << ' ' << net << ' ' << change << ' ' << internal << ' '
                    << residual << ' ' << tolerance << ' ' << verdict_text << '\n';
            }
            std::array<amrex::Real, FaceCount> total_face_fluxes{};
            for (int f = 0; f < FaceCount; ++f) {
                total_face_fluxes[f] = reduced_faces[VaporDensity][f] + reduced_faces[CloudDensity][f];
            }
            const amrex::Real total_net_flux = total_face_fluxes[0] - total_face_fluxes[1] +
                total_face_fluxes[2] - total_face_fluxes[3] + total_face_fluxes[4] - total_face_fluxes[5];
            const amrex::Real total_delta = reduced_current[VaporDensity] + reduced_current[CloudDensity] -
                initial[VaporDensity] - initial[CloudDensity];
            const amrex::Real total_micro = reduced_micro[VaporDensity] + reduced_micro[CloudDensity];
            const amrex::Real total_imbalance = total_delta - total_net_flux - total_micro;
            const amrex::Real total_magnitude = std::max({amrex::Real(1.0), std::abs(total_delta),
                std::abs(total_net_flux), std::abs(total_micro)});
            amrex::Real total_face_flux_scale = amrex::Real(0.0);
            for (const auto value : total_face_fluxes) { total_face_flux_scale += std::abs(value); }
            const amrex::Real total_threshold = amrex::Real(128.0) *
                std::numeric_limits<amrex::Real>::epsilon() *
                (static_cast<amrex::Real>(geom.Domain().numPts() + FaceCount) * total_magnitude +
                 total_face_flux_scale + std::abs(total_micro));
            const bool total_passes = std::abs(total_imbalance) <= total_threshold;
            out << m_period_start_step << ' ' << m_period_start_time << ' '
                << step << ' ' << time << " total_nonprecipitating_water mixing_ratio_density";
            for (const auto value : total_face_fluxes) { out << ' ' << value; }
            out << ' ' << total_net_flux << ' ' << total_delta << ' ' << total_micro << ' '
                << total_imbalance << ' ' << total_threshold << ' '
                << (total_passes ? "PASS" : "FAIL") << '\n';
        }
        m_baseline_state = current;
        m_accumulated_faces = {};
        m_micro_increment = {};
        m_first_stage_faces = {};
        m_has_first_stage = {};
        m_period_start_step = step;
        m_period_start_time = time;
    }

private:
    int m_budget_period = 0;
    int m_period_start_step = 0;
    double m_period_start_time = 0.0;
    bool m_baseline_set = false;
    std::array<bool, ScalarCount> m_has_first_stage{};
    std::array<amrex::Real, ScalarCount> m_baseline_state{};
    std::array<amrex::Real, ScalarCount> m_micro_increment{};
    std::array<std::array<amrex::Real, FaceCount>, ScalarCount> m_first_stage_faces{};
    std::array<std::array<amrex::Real, FaceCount>, ScalarCount> m_accumulated_faces{};
};

#endif
