#ifndef ATMSIM_MASS_SOURCE_H_
#define ATMSIM_MASS_SOURCE_H_

#include <functional>
#include <cmath>
#include <memory>
#include <set>
#include <sstream>
#include <string>

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>

#include "AtmSim_IndexMap.H"
#include "AtmSim_LengthScaleCellSize.H"

namespace atmsim_injection {

struct InjectionFootprint
{
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> problo;
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dx;
    amrex::GpuArray<amrex::Real,2> period;
    amrex::Real x0, y0, r2, hmax;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
in_injection_zone (int i, int j, int k,
           amrex::Array4<amrex::Real const> const& z,
           amrex::Array4<amrex::Real const> const& zg, int kg,
           InjectionFootprint const& zone) noexcept
{
    const auto& period = zone.period;
    amrex::Real ddx = zone.problo[0] + (i + amrex::Real(0.5)) * zone.dx[0] - zone.x0;
    amrex::Real ddy = zone.problo[1] + (j + amrex::Real(0.5)) * zone.dx[1] - zone.y0;
    const amrex::Real ipx = (period[0] > 0) ? amrex::Real(1) / period[0] : amrex::Real(0);
    const amrex::Real ipy = (period[1] > 0) ? amrex::Real(1) / period[1] : amrex::Real(0);
    ddx -= period[0] * std::floor(ddx * ipx + amrex::Real(0.5));
    ddy -= period[1] * std::floor(ddy * ipy + amrex::Real(0.5));
    if (ddx * ddx + ddy * ddy > zone.r2) { return false; }
    const amrex::Real g  = amrex::Real(0.25) * (zg(i,j,kg) + zg(i+1,j,kg) + zg(i,j+1,kg) + zg(i+1,j+1,kg));
    const amrex::Real zc = amrex::Real(0.125) * (z(i,j,k  ) + z(i+1,j,k  ) + z(i,j+1,k  ) + z(i+1,j+1,k  ) +
                                                 z(i,j,k+1) + z(i+1,j,k+1) + z(i,j+1,k+1) + z(i+1,j+1,k+1));
    return zc - g < zone.hmax;
}

inline amrex::GpuArray<amrex::Real,2>
periodic_domain_lengths (const amrex::Geometry& geom)
{
    return {geom.isPeriodic(0) ? geom.ProbLength(0) : amrex::Real(0),
            geom.isPeriodic(1) ? geom.ProbLength(1) : amrex::Real(0)};
}

}

class CylinderMassInjector
{
public:
    static std::unique_ptr<CylinderMassInjector> create_from_params ()
    {
        const std::string prefix = "sim.mass_source.";
        const std::set<std::string> known = {"rate", "rate_file", "center", "radius",
                                             "height", "pottemp", "tracer"};
        bool any = false;
        for (const auto& name : amrex::ParmParse::getEntries("sim.mass_source")) {
            if (name.rfind(prefix, 0) == 0) {
                any = true;
                if (known.count(name.substr(prefix.size())) == 0) {
                    amrex::Abort("sim.mass_source: unknown input " + name + "; the inputs are rate, "
                                 "rate_file, center, radius, height, pottemp and tracer");
                }
            }
        }
        amrex::ParmParse pp("sim.mass_source");
        if (!pp.contains("rate") && !pp.contains("rate_file")) {
            if (any) {
                amrex::Abort("sim.mass_source: inputs are given but neither sim.mass_source.rate "
                             "nor sim.mass_source.rate_file");
            }
            return nullptr;
        }
        if (pp.contains("rate") && pp.contains("rate_file")) {
            amrex::Abort("sim.mass_source: give rate or rate_file, not both");
        }

        auto ms = std::make_unique<CylinderMassInjector>();
        amrex::Vector<amrex::Real> c;
        pp.getarr("center", c);
        if (c.size() != 2) { amrex::Abort("sim.mass_source.center must be two values: x y"); }
        ms->m_center_x = c[0];
        ms->m_center_y = c[1];
        pp.get("radius", ms->m_radius);
        pp.get("height", ms->m_height);
        if (!(ms->m_radius > 0) || !(ms->m_height > 0)) {
            amrex::Abort("sim.mass_source.radius and height must be positive");
        }
        ms->m_theta_is_fixed = pp.query("pottemp", ms->m_vertex_angle);
        if (ms->m_theta_is_fixed && !(ms->m_vertex_angle > 0)) {
            amrex::Abort("sim.mass_source.pottemp must be positive");
        }
        pp.query("tracer", ms->m_inject_as_tracer);

        if (pp.contains("rate")) {
            amrex::Real r;
            pp.get("rate", r);
            if (!(r >= 0)) { amrex::Abort("sim.mass_source.rate must be zero or positive"); }
            ms->m_t    = {amrex::Real(0)};
            ms->m_mass_rates = {r};
            ms->m_mcoef_steady = true;
        } else {
            std::string fname;
            pp.get("rate_file", fname);
            ms->load_rate_table(fname);
        }

        amrex::Print() << "Mass source: center (" << ms->m_center_x << ", " << ms->m_center_y << ") m, radius "
                       << ms->m_radius << " m, up to " << ms->m_height << " m above the ground; ";
        if (ms->m_mcoef_steady) {
            amrex::Print() << "constant rate " << ms->m_mass_rates[0] << " kg/s";
        } else {
            amrex::Print() << ms->m_t.size() << "-point rate table, t = " << ms->m_t.front()
                           << " to " << ms->m_t.back() << " s, total "
                           << ms->total_mass() << " kg";
        }
        if (ms->m_theta_is_fixed) {
            amrex::Print() << "; pottemp " << ms->m_vertex_angle << " K";
        } else {
            amrex::Print() << "; at the pottemp of each cell";
        }
        amrex::Print() << (ms->m_inject_as_tracer ? "; tracer in rhoadv_0" : "") << std::endl;
        return ms;
    }

    [[nodiscard]] amrex::Real x0 () const { return m_center_x; }
    [[nodiscard]] amrex::Real y0 () const { return m_center_y; }

    [[nodiscard]] amrex::Real rate (amrex::Real t) const
    {
        if (m_mcoef_steady) { return m_mass_rates[0]; }
        if (t < m_t.front() || t > m_t.back()) { return amrex::Real(0); }
        amrex::Long n = 1;
        while (n < m_t.size() - 1 && m_t[n] < t) { ++n; }
        const amrex::Real w = (t - m_t[n-1]) / (m_t[n] - m_t[n-1]);
        return (amrex::Real(1) - w) * m_mass_rates[n-1] + w * m_mass_rates[n];
    }

    [[nodiscard]] amrex::Real total_mass () const
    {
        amrex::Real m = 0;
        for (amrex::Long n = 1; n < m_t.size(); ++n) {
            m += amrex::Real(0.5) * (m_mass_rates[n] + m_mass_rates[n-1]) * (m_t[n] - m_t[n-1]);
        }
        return m;
    }

    void refresh_level_geom (int finest_level,
                          const amrex::Vector<amrex::Geometry>& geom,
                          const amrex::Vector<amrex::BoxArray>& grids,
                          const amrex::Vector<amrex::DistributionMapping>& dmap,
                          const amrex::Vector<amrex::IntVect>& ref_ratio,
                          const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& z_phys_nd,
                          const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& detJ,
                          const amrex::Vector<const amrex::MultiFab*>& mf_scale_x,
                          const amrex::Vector<const amrex::MultiFab*>& mf_scale_y,
                          const std::function<void(int, amrex::MultiFab&)>& set_ground_field)
    {
        bool same = (finest_level + 1 == static_cast<int>(m_lev.size()));
        for (int lev = 0; same && lev <= finest_level; ++lev) {
            same = (m_lev[lev].ba == grids[lev]) && (m_lev[lev].dm == dmap[lev]);
        }
        if (same) { return; }

        m_lev.clear();
        m_lev.resize(finest_level + 1);
        m_total_volume = 0;
        for (int lev = 0; lev <= finest_level; ++lev) {
            SourceLevelGrid& lg = m_lev[lev];
            lg.ba = grids[lev];
            lg.dm = dmap[lev];

            const int kg = geom[lev].Domain().smallEnd(2);
            AMREX_ALWAYS_ASSERT(z_phys_nd[lev] && detJ[lev]);
            amrex::BoxList bl = z_phys_nd[lev]->boxArray().boxList();
            for (auto& b : bl) { b.setRange(2, kg); }
            lg.ground = std::make_unique<amrex::MultiFab>(amrex::BoxArray(std::move(bl)),
                                                          z_phys_nd[lev]->DistributionMap(), 1, 0);
            set_ground_field(lev, *lg.ground);

            std::unique_ptr<amrex::iMultiFab> uncovered;
            if (lev < finest_level) {
                uncovered = std::make_unique<amrex::iMultiFab>(
                    amrex::makeFineMask(grids[lev], dmap[lev], grids[lev+1], ref_ratio[lev], 1, 0));
            }

            const atmsim_injection::InjectionFootprint zone = footprint_on(geom[lev]);
            const auto len = CellSpacingArray(geom[lev]);
            const amrex::Real dV0 = len[0] * len[1] * len[2];

            amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum> reduce_op;
            amrex::ReduceData<amrex::Real, amrex::Real> reduce_data(reduce_op);
            for (amrex::MFIter mfi(grids[lev], dmap[lev]); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.validbox();
                auto z  = z_phys_nd[lev]->const_array(mfi);
                auto zg = lg.ground->const_array(mfi);
                auto dj = detJ[lev]->const_array(mfi);
                auto mx = mf_scale_x[lev]->const_array(mfi);
                auto my = mf_scale_y[lev]->const_array(mfi);
                const bool is_masked = (uncovered != nullptr);
                auto msk = is_masked ? uncovered->const_array(mfi) : amrex::Array4<int const>{};
                reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<amrex::Real, amrex::Real>
                    {
                        if (!atmsim_injection::in_injection_zone(i,j,k,z,zg,kg,zone)) {
                            return {amrex::Real(0), amrex::Real(0)};
                        }
                        const amrex::Real dV = dV0 * dj(i,j,k) / (mx(i,j,0) * my(i,j,0));
                        const amrex::Real u  = (!is_masked || msk(i,j,k) == 1) ? dV : amrex::Real(0);
                        return {dV, u};
                    });
            }
            auto hv = reduce_data.value(reduce_op);
            amrex::Real v[2] = {amrex::get<0>(hv), amrex::get<1>(hv)};
            amrex::ParallelDescriptor::ReduceRealSum(v, 2);
            lg.volume = v[0];
            m_total_volume += v[1];
        }

        if (!(m_total_volume > 0)) {
            amrex::Abort("sim.mass_source: no cell center lies inside the source region on any level; "
                         "make radius or height larger, or check that center is inside the domain");
        }
        amrex::Print() << "Mass source: region volume " << m_total_volume << " m^3 on the composite grid";
        for (int lev = 0; lev <= finest_level; ++lev) {
            amrex::Print() << (lev == 0 ? " (" : ", ") << "level " << lev << ": " << m_lev[lev].volume << " m^3";
        }
        amrex::Print() << ")" << std::endl;
    }

    void add_tendencies (int level,
                      amrex::MultiFab& center_source,
                      const amrex::MultiFab& cons,
                      const amrex::MultiFab* z_phys_nd,
                      const amrex::Geometry& geom,
                      amrex::Real time) const
    {
        AMREX_ALWAYS_ASSERT(level < static_cast<int>(m_lev.size()) && m_total_volume > 0);
        const SourceLevelGrid& lg = m_lev[level];
        const amrex::Real melt_flux = rate(time);
        if (melt_flux == amrex::Real(0) || lg.volume == amrex::Real(0)) { return; }

        const int  kg     = geom.Domain().smallEnd(2);
        const atmsim_injection::InjectionFootprint zone = footprint_on(geom);
        AMREX_ALWAYS_ASSERT(z_phys_nd != nullptr);

        const amrex::Real S = melt_flux / m_total_volume;
        const bool theta_is_fixed = m_theta_is_fixed;
        const amrex::Real source_theta = m_vertex_angle;
        const bool tracer = m_inject_as_tracer;

        for (amrex::MFIter mfi(cons); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox();
            auto z   = z_phys_nd->const_array(mfi);
            auto zg  = lg.ground->const_array(mfi);
            auto c   = cons.const_array(mfi);
            auto src = center_source.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (!atmsim_injection::in_injection_zone(i,j,k,z,zg,kg,zone)) { return; }
                const amrex::Real th = theta_is_fixed ? source_theta : c(i,j,k,RhoPotTemp_comp) / c(i,j,k,ConsDensity_comp);
                src(i,j,k,ConsDensity_comp)      += S;
                src(i,j,k,RhoPotTemp_comp) += S * th;
                if (tracer) { src(i,j,k,RhoTracer_comp) += S; }
            });
        }
    }

private:
    [[nodiscard]] atmsim_injection::InjectionFootprint footprint_on (const amrex::Geometry& geom) const
    {
        return {geom.ProbLoArray(), geom.CellSizeArray(), atmsim_injection::periodic_domain_lengths(geom),
                m_center_x, m_center_y, m_radius * m_radius, m_height};
    }

    void load_rate_table (const std::string& fname)
    {
        amrex::Vector<char> chars;
        amrex::ParallelDescriptor::ReadAndBcastFile(fname, chars);
        std::istringstream is(std::string(chars.dataPtr()));
        std::string line;
        while (std::getline(is, line)) {
            std::string data = line.substr(0, line.find('#'));
            if (data.find_first_not_of(" \t\r") == std::string::npos) { continue; }
            std::istringstream ls(data);
            amrex::Real t, m;
            std::string extra;
            if (!(ls >> t >> m) || (ls >> extra)) {
                amrex::Abort("sim.mass_source.rate_file " + fname + ": a line is not two numbers, "
                             "time and rate: " + line);
            }
            if (!m_t.empty() && t <= m_t.back()) {
                amrex::Abort("sim.mass_source.rate_file " + fname + ": times must increase strictly");
            }
            if (!(m >= 0)) {
                amrex::Abort("sim.mass_source.rate_file " + fname + ": rates must be zero or positive");
            }
            m_t.push_back(t);
            m_mass_rates.push_back(m);
        }
        if (m_t.size() < 2) {
            amrex::Abort("sim.mass_source.rate_file " + fname + ": needs at least two rows");
        }
    }

    struct SourceLevelGrid {
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        std::unique_ptr<amrex::MultiFab> ground;
        amrex::Real volume = 0;
    };

    amrex::Real m_center_x = 0, m_center_y = 0, m_radius = 0, m_height = 0;
    amrex::Real m_vertex_angle = 0;
    bool m_theta_is_fixed = false;
    bool m_inject_as_tracer = true;
    bool m_mcoef_steady = false;
    amrex::Vector<amrex::Real> m_t, m_mass_rates;

    amrex::Vector<SourceLevelGrid> m_lev;
    amrex::Real m_total_volume = 0;
};

#endif
