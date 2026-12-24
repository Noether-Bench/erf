#include "ATMSIM_DropletMoist.H"

#include "ATMSIM_TerrainCoordMap.H"
#include <AMReX_Algorithm.H>
#include <AMReX_ParmParse.H>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <set>
#include <sstream>

using namespace amrex;

namespace {
void open_timeseries_file (std::ofstream& out, const std::string& path, const std::string& header,
                  bool restart, double time)
{
    const bool append = restart && std::filesystem::exists(path);
    if (append) {
        std::ifstream in(path, std::ios::binary);
        std::istringstream expected(header);
        std::string line, want;
        while (std::getline(expected, want)) {
            if (!std::getline(in, line) || line != want) {
                Abort("SDM DSD: incompatible probe header in " + path);
            }
        }
        for (;;) {
            const auto offset = in.tellg();
            if (!std::getline(in, line)) {
                if (!in.eof()) { Abort("SDM DSD: error reading " + path); }
                break;
            }
            if (in.eof()) {
                in.close();
                std::filesystem::resize_file(path, static_cast<std::uintmax_t>(offset));
                break;
            }
            double t;
            if (!(std::istringstream(line) >> t)) { Abort("SDM DSD: invalid time in " + path); }
            if (t >= time) {
                in.close();
                std::filesystem::resize_file(path, static_cast<std::uintmax_t>(offset));
                break;
            }
        }
    }
    out.open(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!out) { FileOpenFailed(path); }
    if (!append) { out << header; }
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
}
}

void DropletMoist::loadDsdProbeConfig ()
{
    ParmParse pp(m_name);
    Vector<std::string> names;
    if (!pp.queryarr("dsd_probe_names", names)) { return; }
    pp.query("dsd_probe_interval", m_size_probe_interval);
    if (m_size_probe_interval <= 0) { Abort(m_name + ".dsd_probe_interval must be positive"); }
    std::set<std::string> seen;
    for (const auto& name : names) {
        if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
                != std::string::npos || !seen.insert(name).second) {
            Abort("SDM DSD: invalid or duplicate probe name: " + name);
        }
        auto& p = m_size_hist_probes.emplace_back();
        p.name = name;
        const auto prefix = m_name + "." + name;
        ParmParse cfg(prefix);
        auto fail = [&](const std::string& msg) { Abort(prefix + ": " + msg); };
        p.by_index = cfg.contains("cell");
        const bool corners = cfg.contains("box_lo") || cfg.contains("box_hi");
        const bool centered = cfg.contains("center") || cfg.contains("side_lengths");
        if (int(p.by_index) + int(corners) + int(centered) != 1) {
            fail("give exactly one of cell, box_lo/box_hi, or center/side_lengths");
        }
        if (p.by_index) {
            cfg.getarr("cell", p.cell);
            if (!m_geom.Domain().contains(p.cell)) { fail("cell is outside the level-0 grid"); }
        } else {
            Vector<Real> a, b;
            cfg.getarr(corners ? "box_lo" : "center", a);
            cfg.getarr(corners ? "box_hi" : "side_lengths", b);
            if (centered && b.size() == 1) { b.assign(3, Real(b[0])); }
            if (a.size() != 3 || b.size() != 3) { fail("expected three coordinates per corner or center and one or three side lengths"); }
            for (int d = 0; d < 3; ++d) {
                p.lo[d] = corners ? a[d] : a[d] - b[d]/2;
                p.hi[d] = corners ? b[d] : a[d] + b[d]/2;
                if (!std::isfinite(p.lo[d]) || !std::isfinite(p.hi[d]) || p.hi[d] <= p.lo[d]) { fail("invalid box extent"); }
                if ((d < 2 || !m_nonuniform_dz) && (p.lo[d] < m_geom.ProbLo(d) || p.hi[d] > m_geom.ProbHi(d))) {
                    fail("box extends outside the domain");
                }
            }
        }
        constexpr int bin_count_limit = (std::numeric_limits<int>::max()-1)/2;
        if (cfg.contains("r_edges")) {
            if (cfg.contains("rmin") || cfg.contains("rmax") || cfg.contains("nbins") || cfg.contains("spacing")) {
                fail("r_edges cannot be combined with generated-bin parameters");
            }
            cfg.getarr("r_edges", p.edges);
        } else {
            double lo, hi;
            int n;
            std::string spacing = "linear";
            cfg.get("rmin", lo); cfg.get("rmax", hi); cfg.get("nbins", n); cfg.query("spacing", spacing);
            if (n < 1 || n > bin_count_limit || !std::isfinite(lo) || !std::isfinite(hi) || !(0 <= lo && lo < hi)
                || (spacing != "linear" && spacing != "log") || (spacing == "log" && lo == 0)) {
                fail("invalid rmin/rmax/nbins/spacing (log requires rmin > 0)");
            }
            p.edges.resize(n+1);
            p.edges.front() = lo; p.edges.back() = hi;
            for (int i = 1; i < n; ++i) {
                const double f = static_cast<double>(i)/n;
                p.edges[i] = spacing == "log" ? std::exp(std::lerp(std::log(lo), std::log(hi), f)) : std::lerp(lo, hi, f);
            }
        }
        if (p.edges.size() < 2) { fail("expected at least two radius edges"); }
        if (p.edges.size()-1 > bin_count_limit) { fail("too many radius bins"); }
        double prev = -1;
        for (const auto edge : p.edges) {
            if (!std::isfinite(edge) || edge < 0 || edge <= prev) { fail("radius edges must be finite, nonnegative and strictly increasing"); }
            prev = edge;
        }
        cfg.query("emit_mass_weighted", p.emit_mass_weighted);
        p.device_bin_edges.resize(p.edges.size());
        Gpu::copy(Gpu::hostToDevice, p.edges.begin(), p.edges.end(), p.device_bin_edges.begin());
        p.sums.resize((p.edges.size()-1)*(p.emit_mass_weighted ? 2 : 1) + 1);
        p.histogram.resize(p.sums.size());
    }
}

void DropletMoist::recordDsdProbes (int step, Real time, const Vector<UniqueFabPtr>& z_node_heights)
{
    BL_PROFILE("DropletMoist::recordDsdProbes()");
    const bool due = step % m_size_probe_interval == 0;
    const auto& pc = *m_droplet_container;
    const int water = real_species_idx(m_water_slot, m_num_aerosol_kinds, m_num_kinds);
    const double rho_zface_store = pc.lookupSpeciesMaterial(Substance::Name::H2O).m_mass_density;
    const auto& g0 = pc.Geom(0);
    const auto io = ParallelDescriptor::IOProcessorNumber();
    for (auto& probe : m_size_hist_probes) {
        const int n = static_cast<int>(probe.edges.size())-1;
        const bool by_index = probe.by_index, mass = probe.emit_mass_weighted;
        const auto lo = probe.lo, hi = probe.hi;
        if (ParallelDescriptor::IOProcessor() && !probe.output.is_open()) {
            std::ostringstream header;
            header << std::setprecision(std::numeric_limits<double>::max_digits10)
                   << "# SDM DSD v1: liquid_distribution-water-equivalent radius; bin-integrated concentrations\n";
            if (by_index) {
                header << "# level0_cell " << probe.cell << " domain " << g0.Domain() << " bounds_m " << g0.ProbDomain();
            } else {
                header << "# box_lo_m " << lo[0] << ' ' << lo[1] << ' ' << lo[2]
                       << " box_hi_m " << hi[0] << ' ' << hi[1] << ' ' << hi[2];
            }
            header << "\n# radius_edges_m:";
            for (double r : probe.edges) { header << ' ' << r; }
            header << "\n# time_s";
            for (int b = 0; b < n; ++b) { header << " N" << b << "[m^-3]"; }
            if (mass) { for (int b = 0; b < n; ++b) { header << " M" << b << "[kg/m^3]"; } }
            header << '\n';
            open_timeseries_file(probe.output, probe.name + ".dsd", header.str(), m_from_restart, time);
        }
        if (!due) { continue; }

        std::fill(probe.sums.begin(), probe.sums.end(), 0.0);
        Gpu::copy(Gpu::hostToDevice, probe.sums.begin(), probe.sums.end(), probe.histogram.begin());
        auto* hist = probe.histogram.data();
        const auto* edges = probe.device_bin_edges.data();
        Box cells(probe.cell, probe.cell);
        for (int lev = 0; lev <= pc.finestLevel(); ++lev) {
            if (by_index && lev > 0) { cells.refine(pc.GetParGDB()->refRatio(lev-1)); }
            const auto& geom = pc.Geom(lev);
            const auto plo = geom.ProbLoArray(), dxi = geom.InvCellSizeArray();
            const auto domain = geom.Domain();
            Box candidates = by_index ? cells : domain;
            if (!by_index) {
                for (int d = 0; d < (m_nonuniform_dz ? 2 : 3); ++d) {
                    candidates.setSmall(d, domain.smallEnd(d) + static_cast<int>(std::floor((lo[d]-plo[d])*dxi[d])));
                    candidates.setBig(d, domain.smallEnd(d) + static_cast<int>(std::floor((hi[d]-plo[d])*dxi[d])));
                }
            }
            for (CloudDropPC::ParConstIterType pti(pc, lev); pti.isValid(); ++pti) {
                if (!pti.tilebox().intersects(candidates)) { continue; }
                const auto ptd = pti.GetParticleTile().getConstParticleTileData();
                const auto z = !by_index && m_nonuniform_dz ? z_node_heights[lev]->const_array(pti) : Array4<const Real>{};
                ParallelFor(pti.numParticles(), [=] AMREX_GPU_DEVICE (int i) noexcept {
                    const auto& p = ptd.m_aos[i];
                    if (p.id() <= 0 || ptd.m_runtime_idata[CloudDropPCDefn::DropIntSoA_RT::active][i] <= 0) { return; }
                    if (by_index) {
                        if (!cells.contains(getParticleCell(p, plo, dxi, domain))) { return; }
                    } else {
                        const Real x = p.pos(0), y = p.pos(1);
                        if (x < lo[0] || x >= hi[0] || y < lo[1] || y >= hi[1]) { return; }
                        const Real h = ATMSIM::ParticleCoordMap::height_from_zeta(x, y, p.pos(2), plo, dxi, z);
                        if (h < lo[2] || h >= hi[2]) { return; }
                    }
                    const double mw = ptd.m_runtime_rdata[water][i];
                    if (!(mw > 0)) { return; }
                    const double r = std::cbrt(mw/(sphere_volume_factor*rho_zface_store));
                    if (!(r >= edges[0] && r < edges[n])) { return; }
                    const int b = static_cast<int>(amrex::upper_bound(edges, edges+n+1, r) - edges)-1;
                    const double xi = ptd.m_runtime_rdata[CloudDropPCDefn::DropRealSoA_RT::droplet_weight][i];
                    Gpu::Atomic::AddNoRet(hist+b, xi);
                    if (mass) { Gpu::Atomic::AddNoRet(hist+n+b, xi*mw); }
                });
            }
        }
        Gpu::copy(Gpu::deviceToHost, probe.histogram.begin(), probe.histogram.end(), probe.sums.begin());
        if (by_index && m_nonuniform_dz) {
            const auto c = probe.cell;
            const auto dx0 = g0.CellSizeArray();
            for (MFIter mfi(*z_node_heights[0]); mfi.isValid(); ++mfi) {
                if (enclosedCells(mfi.validbox()).contains(c)) {
                    const DropCellGeometry vol{dx0, z_node_heights[0]->const_array(mfi), true};
                    probe.sums.back() = Reduce::Sum<double>(1, [=] AMREX_GPU_DEVICE (int) noexcept -> double {
                        return vol(c[0],c[1],c[2]);
                    });
                }
            }
        } else if (ParallelDescriptor::IOProcessor()) {
            probe.sums.back() = by_index ? g0.CellSize(0)*g0.CellSize(1)*g0.CellSize(2)
                                        : (hi[0]-lo[0])*(hi[1]-lo[1])*(hi[2]-lo[2]);
        }
        ParallelDescriptor::ReduceRealSum(probe.sums.data(), static_cast<int>(probe.sums.size()), io);
        if (ParallelDescriptor::IOProcessor()) {
            const double volume = probe.sums.back();
            if (!std::isfinite(volume) || volume <= 0) { Abort("SDM DSD: invalid sample volume for " + probe.name); }
            probe.output << time;
            for (int b = 0; b < n*(mass ? 2 : 1); ++b) { probe.output << ' ' << probe.sums[b]/volume; }
            probe.output << std::endl;
            if (!probe.output) { Abort("SDM DSD: error writing " + probe.name + ".dsd"); }
        }
    }
}
