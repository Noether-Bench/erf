#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <AMReX_GpuLaunch.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Math.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#include <AMReX_Utility.H>
#include <AMReX_VisMF.H>

#include "ATMSIM_MesoSurfaceFields.H"
#include "ATMSIM_RestartFieldLoader.H"

using namespace amrex;

namespace {

const char* const ckpt_mf_prefix = "MESOSfc_";

const char* const ckpt_magic   = "MesoSurfaceFields";
constexpr int     ckpt_version = 1;

void
prolong_from_coarse (MultiFab& fine, const MultiFab& crse, const IntVect& ratio)
{
    const int ncomp = fine.nComp();
    const int rx = ratio[0];
    const int ry = ratio[1];
    BoxArray cba = fine.boxArray();
    cba.coarsen(IntVect(rx, ry, 1));
    MultiFab ctmp(cba, fine.DistributionMap(), ncomp, 0);
    ctmp.ParallelCopy(crse, 0, 0, ncomp, IntVect(0), IntVect(0));
    for (MFIter mfi(fine, false); mfi.isValid(); ++mfi) {
        const Array4<Real>       f = fine.array(mfi);
        const Array4<const Real> c = ctmp.const_array(mfi);
        ParallelFor(mfi.validbox(), ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            f(i, j, k, n) = c(amrex::coarsen(i, rx), amrex::coarsen(j, ry), k, n);
        });
    }
}

}

const std::array<MesoSurfaceFields::Descriptor, MesoSurfaceFields::field_total>&
MesoSurfaceFields::catalog ()
{
    constexpr Real lo0 = Real(0.0);
    constexpr Real hi1 = Real(1.0);
    static const std::array<Descriptor, field_total> table{{
        {Field::LAI,    "LAI",    Kind::Surface,     "m2/m2",  lo0,  Real(100.0)},
        {Field::VEG_FRACTION, "VEG_FRACTION", Kind::Surface,     "%",      lo0,  Real(100.0)},
        {Field::TMN,    "TMN",    Kind::Surface,     "K",      lo0,  Real(1000.0)},
        {Field::ZNT,    "ZNT",    Kind::Surface,     "m",      lo0,  Real(100.0)},
        {Field::SHORTWAVE_REFL, "SHORTWAVE_REFL", Kind::Surface,     "1",      lo0,  hi1},
        {Field::BARE_REFLECT, "BARE_REFLECT", Kind::Surface,     "1",      lo0,  hi1},
        {Field::EMISSIVITY,  "EMISSIVITY",  Kind::Surface,     "1",      lo0,  hi1},
        {Field::ICE_COVER, "ICE_COVER", Kind::Surface,     "1",      lo0,  hi1},
        {Field::WATER_EQUIV,   "WATER_EQUIV",   Kind::Surface,     "kg/m2",  lo0,  Real(1.0e6)},
        {Field::PACK_DEPTH,  "PACK_DEPTH",  Kind::Surface,     "m",      lo0,  Real(1.0e4)},
        {Field::ObstacleHeights, "building_heights", Kind::Surface, "m AGL", lo0, Real(1.0e4)},
        {Field::SOIL_TEMP,   "SOIL_TEMP",   Kind::SoilLayered,   "K",      lo0,  Real(1000.0)},
        {Field::SOIL_MOIST,  "SOIL_MOIST",  Kind::SoilLayered,   "m3/m3",  lo0,  hi1},
        {Field::ZS,     "ZS",     Kind::ColumnProfile, "m",      lo0,  Real(1.0e4)},
        {Field::DZS,    "DZS",    Kind::ColumnProfile, "m",      lo0,  Real(1.0e4)},
    }};
    return table;
}

const MesoSurfaceFields::Descriptor*
MesoSurfaceFields::find (const std::string& file_var_name)
{
    for (const auto& d : catalog()) {
        if (file_var_name == d.file_var_name) { return &d; }
    }
    return nullptr;
}

void
MesoSurfaceFields::resize (int nlevs)
{
    m_input_fields.resize(nlevs);
    m_field_tally.resize(nlevs);
    m_layer_depth.resize(nlevs);
    m_layer_width.resize(nlevs);
}

bool
MesoSurfaceFields::has_any_field (int lev) const
{
    if (lev < 0 || lev >= num_levels()) { return false; }
    for (const auto& f : m_input_fields[lev]) {
        if (f) { return true; }
    }
    return !m_layer_depth[lev].empty() || !m_layer_width[lev].empty();
}

void
MesoSurfaceFields::clear (int lev)
{
    if (lev < 0 || lev >= num_levels()) { return; }
    if (has_any_field(lev)) {
        Print() << "   mesoinput land and soil fields at level " << lev << " are dropped\n";
    }
    for (auto& f : m_input_fields[lev]) { f.reset(); }
    m_field_tally[lev] = {};
    m_layer_depth[lev].clear();
    m_layer_width[lev].clear();
}

void
MesoSurfaceFields::drop (int lev, Field id)
{
    if (id == Field::ZS) {
        m_layer_depth[lev].clear();
    } else if (id == Field::DZS) {
        m_layer_width[lev].clear();
    } else {
        m_input_fields[lev][static_cast<int>(id)].reset();
    }
}

void
MesoSurfaceFields::store_layer_values (int lev, Field id, const FArrayBox& src)
{
    AMREX_ALWAYS_ASSERT(lev >= 0 && lev < num_levels());
    AMREX_ALWAYS_ASSERT(id == Field::ZS || id == Field::DZS);
    const Descriptor& d = catalog()[static_cast<int>(id)];
    FieldTally& p = m_field_tally[lev][static_cast<int>(id)];
    auto& dst = (id == Field::DZS) ? m_layer_width[lev] : m_layer_depth[lev];
    const Box& sbx = src.box();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sbx.ok(),
        "MesoSurfaceFields::store_layer_values: this rank holds no part of the soil layer column");
    if (p.conflict) { return; }

    const auto arr = src.const_array();
    const int ilo  = sbx.smallEnd(0);
    const int jlo  = sbx.smallEnd(1);
    const int n_layer_cells = sbx.length(2);
    Vector<Real> vals(n_layer_cells);
    std::string reason;
    bool column_all_zero = true;
    for (int n = 0; n < n_layer_cells; ++n) {
        vals[n] = arr(ilo, jlo, sbx.smallEnd(2) + n);
        if (!std::isfinite(vals[n])) {
            reason = "a value is not finite";
            break;
        }
        column_all_zero = column_all_zero && (vals[n] == Real(0.0));
    }
    if (reason.empty() && column_all_zero) {
        Print() << "   mesoinput " << d.file_var_name << " at level " << lev
                << " is zero in every soil layer: taken as not given\n";
        return;
    }
    for (int n = 0; reason.empty() && n < n_layer_cells; ++n) {
        if (vals[n] > d.hi) {
            reason = "a value is above the catalog bound";
        } else if (id == Field::DZS && vals[n] <= Real(0.0)) {
            reason = "every soil layer slab_depth must be positive";
        } else if (id == Field::ZS && vals[n] < Real(0.0)) {
            reason = "a soil layer depth is negative";
        } else if (id == Field::ZS && n > 0 && vals[n] <= vals[n-1]) {
            reason = "the soil layer depths must increase, top layer first";
        }
    }
    if (reason.empty() && p.read && !dst.empty() && dst != vals) {
        reason = "two files of the level give different values";
    }
    if (!reason.empty()) {
        Print() << "Warning: mesoinput " << d.file_var_name << " at level " << lev
                << " is not held: " << reason << "\n";
        dst.clear();
        p.conflict = true;
        return;
    }
    const bool first = dst.empty();
    dst = vals;
    p.read = true;
    if (first) {
        Print() << "   mesoinput soil layer "
                << ((id == Field::DZS) ? "thicknesses DZS" : "depths ZS")
                << " at level " << lev << ":";
        for (const Real v : dst) { Print() << " " << v; }
        Print() << " [m]\n";
    }
}

void
MesoSurfaceFields::fill (int lev, Field id,
                        const BoxArray& ba2d,
                        const DistributionMapping& dm,
                        const IntVect& ng,
                        int layer_count,
                        const FArrayBox& src,
                        const Box& native_box)
{
    AMREX_ALWAYS_ASSERT(lev >= 0 && lev < num_levels());
    const int idx = static_cast<int>(id);
    const Descriptor& d = catalog()[idx];
    AMREX_ALWAYS_ASSERT(d.kind != Kind::ColumnProfile);
    FieldTally& p = m_field_tally[lev][idx];
    if (p.conflict) { return; }

    const int ncomp = (d.kind == Kind::SoilLayered) ? layer_count : 1;
    AMREX_ALWAYS_ASSERT(ncomp >= 1);
    auto& mf = m_input_fields[lev][idx];
    if (!p.read) {
        mf = std::make_unique<MultiFab>(ba2d, dm, ncomp, ng);
        mf->setVal(Real(0.0));
        p.read = true;
    } else if (mf->nComp() != ncomp) {
        p.conflict = true;
        return;
    }

    const Box& sbx = src.box();
    const int klo  = sbx.ok() ? sbx.smallEnd(2) : 0;
    const Real lo  = d.lo;
    const Real hi  = d.hi;
    constexpr Real big = std::numeric_limits<Real>::max();

    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpMin, ReduceOpMax> reduce_op;
    ReduceData<Long, Long, Long, Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;

    for (MFIter mfi(*mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();
        for (int dir = 0; dir < 2; ++dir) {
            bx.setSmall(dir, amrex::max(bx.smallEnd(dir), native_box.smallEnd(dir)));
            bx.setBig  (dir, amrex::min(bx.bigEnd(dir),   native_box.bigEnd(dir)));
        }
        if (!bx.ok()) { continue; }

        const bool covered = sbx.ok() &&
            sbx.smallEnd(0) <= bx.smallEnd(0) && sbx.bigEnd(0) >= bx.bigEnd(0) &&
            sbx.smallEnd(1) <= bx.smallEnd(1) && sbx.bigEnd(1) >= bx.bigEnd(1) &&
            sbx.length(2) >= ncomp;
        if (!covered) {
            ++p.n_unmatched;
            continue;
        }

        const Array4<const Real> s = src.const_array();
        const Array4<Real>       a = mf->array(mfi);
        reduce_op.eval(bx, ncomp, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept -> ReduceTuple
        {
            const Real v = s(i, j, klo + n);
            a(i, j, k, n) = v;
            if (!amrex::Math::isfinite(v)) {
                return {Long(1), Long(0), Long(1), big, -big};
            }
            const Long outside = (v < lo || v > hi) ? Long(1) : Long(0);
            return {Long(1), outside, Long(0), v, v};
        });
    }

    const ReduceTuple r = reduce_data.value(reduce_op);
    p.n_filled     += amrex::get<0>(r);
    p.outside_count    += amrex::get<1>(r);
    p.n_nan_values += amrex::get<2>(r);
    p.vmin = amrex::min(p.vmin, amrex::get<3>(r));
    p.vmax = amrex::max(p.vmax, amrex::get<4>(r));
}

void
MesoSurfaceFields::seal_level (int lev, const Periodicity& period)
{
    AMREX_ALWAYS_ASSERT(lev >= 0 && lev < num_levels());
    auto& pending_fills = m_field_tally[lev];

    constexpr int n_per_field = 4;
    std::array<Long, n_per_field*field_total> counts{};
    std::array<Real, 2*field_total> range{};
    for (int f = 0; f < field_total; ++f) {
        counts[n_per_field*f  ] = pending_fills[f].n_filled;
        counts[n_per_field*f+1] = pending_fills[f].outside_count;
        counts[n_per_field*f+2] = pending_fills[f].n_nan_values;
        counts[n_per_field*f+3] = pending_fills[f].n_unmatched;
        range[2*f  ] = -pending_fills[f].vmin;
        range[2*f+1] =  pending_fills[f].vmax;
    }
    ParallelDescriptor::ReduceLongSum(counts.data(), static_cast<int>(counts.size()));
    ParallelDescriptor::ReduceRealMax(range.data(), static_cast<int>(range.size()));

    for (const auto& d : catalog()) {
        const int f = static_cast<int>(d.id);
        if (d.kind == Kind::ColumnProfile || !pending_fills[f].read) { continue; }
        auto& mf = m_input_fields[lev][f];
        AMREX_ALWAYS_ASSERT(mf != nullptr);
        const int  ncomp     = mf->nComp();
        const Long n_expected  = mf->boxArray().numPts() * ncomp;
        const Long n_filled  = counts[n_per_field*f];
        const Long outside_count = counts[n_per_field*f+1];
        const Long n_nan_count  = counts[n_per_field*f+2];
        const Long n_no_src   = counts[n_per_field*f+3];
        const Real vmin = -range[2*f];
        const Real vmax =  range[2*f+1];

        std::ostringstream why;
        if (pending_fills[f].conflict) {
            why << "the files of the level disagree on its number of soil layers";
        } else if (n_no_src > 0 || n_filled != n_expected) {
            why << "the files give " << n_filled << " of the level's " << n_expected << " value(s)";
        } else if (outside_count > 0 || n_nan_count > 0) {
            why << outside_count << " value(s) outside " << d.lo << " to " << d.hi
                << " [" << d.units << "], " << n_nan_count << " not finite";
            if (vmin <= vmax) {
                why << "; the finite values span " << vmin << " to " << vmax;
            }
        }
        if (!why.str().empty()) {
            Print() << "Warning: mesoinput " << d.file_var_name << " at level " << lev
                    << " is not held: " << why.str() << "\n";
            drop(lev, d.id);
            continue;
        }
        Print() << "   mesoinput surface field " << d.file_var_name << " at level " << lev << ": "
                << ncomp << (ncomp == 1 ? " component" : " components")
                << ", min " << vmin << ", max " << vmax << " [" << d.units << "]\n";
        periodic_ghost_fill(*mf, period);
    }

    {
        int n_layer_cells = 0;
        bool agree = true;
        const auto take = [&n_layer_cells, &agree] (int n) {
            if (n == 0) { return; }
            if (n_layer_cells == 0) { n_layer_cells = n; }
            agree = agree && (n == n_layer_cells);
        };
        take(static_cast<int>(m_layer_depth[lev].size()));
        take(static_cast<int>(m_layer_width[lev].size()));
        for (const Field id : {Field::SOIL_TEMP, Field::SOIL_MOIST}) {
            const MultiFab* mf = get(lev, id);
            take(mf ? mf->nComp() : 0);
        }
        if (!agree) {
            Print() << "Warning: mesoinput SOIL_TEMP, SOIL_MOIST, ZS and DZS at level " << lev
                    << " are not held: they do not have the same number of soil layers\n";
            for (const Field id : {Field::SOIL_TEMP, Field::SOIL_MOIST, Field::ZS, Field::DZS}) {
                drop(lev, id);
            }
        }
    }

    pending_fills = {};
}

void
MesoSurfaceFields::periodic_ghost_fill (MultiFab& mf, const Periodicity& period)
{
    if (mf.nGrowVect() == IntVect(0)) { return; }
    const int ncomp = mf.nComp();
    for (MFIter mfi(mf, false); mfi.isValid(); ++mfi) {
        const Dim3 lo = amrex::lbound(mfi.validbox());
        const Dim3 hi = amrex::ubound(mfi.validbox());
        const Array4<Real> a = mf.array(mfi);
        ParallelFor(mfi.fabbox(), ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int ci = amrex::min(amrex::max(i, lo.x), hi.x);
            const int cj = amrex::min(amrex::max(j, lo.y), hi.y);
            if (ci != i || cj != j) { a(i, j, k, n) = a(ci, cj, k, n); }
        });
    }
    mf.FillBoundary(period);

    const Box bound = mf.boxArray().minimalBox();
    const Dim3 blo = amrex::lbound(bound);
    const Dim3 bhi = amrex::ubound(bound);
    const bool px = period.isPeriodic(0);
    const bool py = period.isPeriodic(1);
    for (MFIter mfi(mf, false); mfi.isValid(); ++mfi) {
        const Array4<Real> a = mf.array(mfi);
        ParallelFor(mfi.fabbox(), ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            const int ci = px ? i : amrex::min(amrex::max(i, blo.x), bhi.x);
            const int cj = py ? j : amrex::min(amrex::max(j, blo.y), bhi.y);
            if (ci != i || cj != j) { a(i, j, k, n) = a(ci, cj, k, n); }
        });
    }
}

std::unique_ptr<MultiFab>
MesoSurfaceFields::remap_to_grids (int lev, Field id, const MultiFab* src,
                            const BoxArray& ba2d, const DistributionMapping& dm,
                            const IntVect& ng, const Periodicity& period,
                            const IntVect& ratio) const
{
    const MultiFab* crse = (lev > 0) ? get(lev-1, id) : nullptr;
    if (src == nullptr && crse == nullptr) { return nullptr; }
    const int ncomp = src ? src->nComp() : crse->nComp();

    const bool src_spans = src && src->boxArray().contains(ba2d);
    bool use_coarse = false;
    if (!src_spans) {
        if (crse == nullptr || crse->nComp() != ncomp) { return nullptr; }
        BoxArray cba = ba2d;
        cba.coarsen(IntVect(ratio[0], ratio[1], 1));
        if (!crse->boxArray().contains(cba)) { return nullptr; }
        use_coarse = true;
    }

    auto fresh = std::make_unique<MultiFab>(ba2d, dm, ncomp, ng);
    if (use_coarse) { prolong_from_coarse(*fresh, *crse, ratio); }
    if (src) { fresh->ParallelCopy(*src, 0, 0, ncomp, IntVect(0), IntVect(0)); }
    periodic_ghost_fill(*fresh, period);
    return fresh;
}

void
MesoSurfaceFields::regrid_level (int lev,
                          const BoxArray& new_boxes2d,
                          const DistributionMapping& new_dm,
                          const Periodicity& period,
                          const IntVect& ratio,
                          bool use_coarse_fill,
                          int verbose)
{
    if (lev < 0 || lev >= num_levels()) { return; }
    const Long col_total = new_boxes2d.numPts();

    for (const auto& d : catalog()) {
        if (d.kind == Kind::ColumnProfile) { continue; }
        auto& f = m_input_fields[lev][static_cast<int>(d.id)];
        const MultiFab* crse = (lev > 0) ? get(lev-1, d.id) : nullptr;
        const bool held = (f != nullptr);
        if (!held && !(use_coarse_fill && crse)) { continue; }
        if (held && f->boxArray() == new_boxes2d && f->DistributionMap() == new_dm) { continue; }

        const IntVect ng = held ? f->nGrowVect() : crse->nGrowVect();
        const Long n_reused = (held && verbose > 0) ? amrex::intersect(new_boxes2d, f->boxArray()).numPts() : 0;
        auto fresh = remap_to_grids(lev, d.id, f.get(), new_boxes2d, new_dm, ng, period, ratio);
        if (!fresh) {
            if (held) {
                Print() << "Warning: mesoinput " << d.file_var_name << " at level " << lev
                        << " is dropped: the new grids reach beyond the grids that held it";
                if (lev > 0) {
                    Print() << ", and level " << lev-1
                            << " does not hold it with the same number of components";
                }
                Print() << "\n";
                f.reset();
            }
            continue;
        }
        f = std::move(fresh);
        if (verbose > 0) {
            Real vmin =  std::numeric_limits<Real>::max();
            Real vmax = -std::numeric_limits<Real>::max();
            for (int n = 0; n < f->nComp(); ++n) {
                vmin = amrex::min(vmin, f->min(n));
                vmax = amrex::max(vmax, f->max(n));
            }
            Print() << "   mesoinput surface field " << d.file_var_name << " at level " << lev
                    << " on the new grids: " << f->nComp()
                    << (f->nComp() == 1 ? " component" : " components") << ", "
                    << col_total - n_reused << " of " << col_total << " columns from level "
                    << amrex::max(lev-1, 0) << ", min " << vmin << ", max " << vmax
                    << " [" << d.units << "]\n";
        }
    }

    if (use_coarse_fill && lev > 0) {
        if (m_layer_depth[lev].empty())     { m_layer_depth[lev]     = m_layer_depth[lev-1]; }
        if (m_layer_width[lev].empty()) { m_layer_width[lev] = m_layer_width[lev-1]; }
    }
}

void
MesoSurfaceFields::write_header (std::ostream& os, int nlevels) const
{
    os << ckpt_magic << " " << ckpt_version << "\n" << nlevels << "\n";
    os << std::setprecision(17);
    for (int lev = 0; lev < nlevels; ++lev) {
        std::ostringstream entries;
        entries << std::setprecision(17);
        int n = 0;
        if (lev < num_levels()) {
            for (const auto& d : catalog()) {
                if (d.kind == Kind::ColumnProfile) {
                    const auto& v = (d.id == Field::DZS) ? m_layer_width[lev] : m_layer_depth[lev];
                    if (v.empty()) { continue; }
                    entries << d.file_var_name << " " << v.size();
                    for (const Real x : v) { entries << " " << x; }
                    entries << "\n";
                    ++n;
                } else if (const MultiFab* mf = get(lev, d.id)) {
                    entries << d.file_var_name << " " << mf->nComp() << "\n";
                    ++n;
                }
            }
        }
        os << "Level " << lev << " " << n << "\n" << entries.str();
    }
}

bool
MesoSurfaceFields::read_header_block (std::istream& is, Vector<LevelHeader>& out)
{
    out.clear();
    std::string magic;
    int version = 0;
    int nlevels = 0;
    if (!(is >> magic >> version >> nlevels) || magic != ckpt_magic ||
        version != ckpt_version || nlevels < 0) {
        return false;
    }
    Vector<LevelHeader> levels(nlevels);
    for (int lev = 0; lev < nlevels; ++lev) {
        std::string word;
        int ilev = -1;
        int n = -1;
        if (!(is >> word >> ilev >> n) || word != "Level" || ilev != lev || n < 0) { return false; }
        for (int e = 0; e < n; ++e) {
            std::string name;
            int count = 0;
            if (!(is >> name >> count) || count < 1) { return false; }
            const Descriptor* d = find(name);
            if (d == nullptr) { return false; }
            if (d->kind == Kind::ColumnProfile) {
                Vector<Real> v(count);
                for (auto& x : v) {
                    if (!(is >> x)) { return false; }
                }
                ((d->id == Field::DZS) ? levels[lev].layer_width : levels[lev].soil_total_depth) = v;
            }
            levels[lev].ncomp[static_cast<int>(d->id)] = count;
        }
    }
    out = std::move(levels);
    return true;
}

void
MesoSurfaceFields::dump_checkpoint (const std::string& ckpt_folder, int nlevels) const
{
    if (ParallelDescriptor::IOProcessor()) {
        const std::string name = ckpt_folder + "/" + ckpt_header_file;
        std::ofstream os(name, std::ofstream::out | std::ofstream::trunc);
        write_header(os, nlevels);
        if (!os.good()) { amrex::FileOpenFailed(name); }
    }
    for (int lev = 0; lev < nlevels && lev < num_levels(); ++lev) {
        for (const auto& d : catalog()) {
            if (const MultiFab* mf = get(lev, d.id)) {
                VisMF::Write(*mf, MultiFabFileFullPrefix(lev, ckpt_folder, "Level_",
                                                         std::string(ckpt_mf_prefix) + d.file_var_name));
            }
        }
    }
}

bool
MesoSurfaceFields::restore_surface_fields (const std::string& ckpt_folder, int nlevels,
                                   const Vector<BoxArray>& ba2d,
                                   const Vector<DistributionMapping>& dm,
                                   const IntVect& ng,
                                   const Vector<Periodicity>& period,
                                   const Vector<IntVect>& ratio)
{
    const std::string name = ckpt_folder + "/" + ckpt_header_file;
    if (!atmsim_checkpoint::path_present_on_io(name)) {
        Print() << "   " << name << " is not in the checkpoint (written before the mesoinput "
                << "land and soil fields were stored): none is restored\n";
        return false;
    }

    Vector<char> chars;
    ParallelDescriptor::ReadAndBcastFile(name, chars);
    std::istringstream is(std::string(chars.dataPtr()));
    Vector<LevelHeader> levels;
    if (!read_header_block(is, levels)) {
        Print() << "Warning: " << name << " could not be read: the mesoinput land and soil "
                << "fields are not restored\n";
        return false;
    }

    const int nlev = amrex::min(nlevels, num_levels(), static_cast<int>(levels.size()));
    for (int lev = 0; lev < nlev; ++lev) {
        for (auto& f : m_input_fields[lev]) { f.reset(); }
        m_field_tally[lev] = {};
        m_layer_depth[lev]     = levels[lev].soil_total_depth;
        m_layer_width[lev] = levels[lev].layer_width;
        for (const Field id : {Field::ZS, Field::DZS}) {
            const auto& v = (id == Field::DZS) ? m_layer_width[lev] : m_layer_depth[lev];
            if (v.empty()) { continue; }
            Print() << "   mesoinput soil layer "
                    << ((id == Field::DZS) ? "thicknesses DZS" : "depths ZS")
                    << " at level " << lev << " restored from the checkpoint:";
            for (const Real x : v) { Print() << " " << x; }
            Print() << " [m]\n";
        }
        for (const auto& d : catalog()) {
            const int ncomp = levels[lev].ncomp[static_cast<int>(d.id)];
            if (d.kind == Kind::ColumnProfile || ncomp < 1) { continue; }
            const std::string prefix = MultiFabFileFullPrefix(lev, ckpt_folder, "Level_",
                                                              std::string(ckpt_mf_prefix) + d.file_var_name);
            if (!atmsim_checkpoint::path_present_on_io(prefix + "_H")) {
                Print() << "Warning: " << prefix << " is not in the checkpoint: mesoinput "
                        << d.file_var_name << " at level " << lev << " is not restored\n";
                continue;
            }
            MultiFab src;
            VisMF::Read(src, prefix);
            if (src.nComp() != ncomp) {
                Print() << "Warning: " << prefix << " holds " << src.nComp() << " component(s) and "
                        << name << " lists " << ncomp << ": mesoinput " << d.file_var_name
                        << " at level " << lev << " is not restored\n";
                continue;
            }
            auto& mf = m_input_fields[lev][static_cast<int>(d.id)];
            mf = remap_to_grids(lev, d.id, &src, ba2d[lev], dm[lev], ng, period[lev],
                          (lev > 0) ? ratio[lev-1] : IntVect(1));
            if (!mf) {
                Print() << "Warning: mesoinput " << d.file_var_name << " at level " << lev
                        << " is not restored: this run's grids reach beyond the grids of "
                        << "the checkpoint";
                if (lev > 0) {
                    Print() << ", and level " << lev-1
                            << " does not hold it with the same number of components";
                }
                Print() << "\n";
                continue;
            }
            Real vmin =  std::numeric_limits<Real>::max();
            Real vmax = -std::numeric_limits<Real>::max();
            for (int n = 0; n < ncomp; ++n) {
                vmin = amrex::min(vmin, mf->min(n));
                vmax = amrex::max(vmax, mf->max(n));
            }
            Print() << "   mesoinput surface field " << d.file_var_name << " at level " << lev
                    << " restored from the checkpoint: " << ncomp
                    << (ncomp == 1 ? " component" : " components")
                    << ", min " << vmin << ", max " << vmax << " [" << d.units << "]\n";
        }
    }
    return true;
}
