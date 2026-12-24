#include "AtmSim_SurfaceFluxLayer.H"
#include <AMReX_Algorithm.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_PhysBCFunct.H>
#include "AtmSim_Constants.H"
#include "AtmSim_EarthRelativeWind.H"
#include "AtmSim_SurfaceLayerStress.H"
#include "ATMSIM_SkinTemperature.H"
#include "ATMSIM_SurfaceWetness.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_ConvectiveScale.H"
#include <array>
#include <cerrno>
#include <cfenv>
#include <cstdlib>
#include <iomanip>
#include <limits>

using namespace amrex;

namespace {

struct ColumnClamp
{
    int ilo, ihi, jlo, jhi;

    explicit ColumnClamp (const Box& b)
        : ilo(b.smallEnd(0)), ihi(b.bigEnd(0)), jlo(b.smallEnd(1)), jhi(b.bigEnd(1)) {}

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int i (int ii) const noexcept { return amrex::min(amrex::max(ii, ilo), ihi); }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int j (int jj) const noexcept { return amrex::min(amrex::max(jj, jlo), jhi); }
};

Gpu::HostVector<Real>
load_eb_roughness (std::istream& file, const std::string& fname,
                   const Geometry& geom, int lev)
{
    const std::string context = "SIMILARITY rough_len file \"" + fname + "\" at level " +
                                std::to_string(lev);
    const Box& dom = geom.Domain();
    const int nx = dom.length(0), ny = dom.length(1);
    const Long nvalues = Long(nx) * Long(ny);
    if (nvalues > std::numeric_limits<int>::max()) {
        Abort(context + ": horizontal grid is too large for the rough_len broadcast");
    }
    Gpu::HostVector<Real> values(nvalues);
    Vector<Long> node_line_map((Long(nx)+1) * (Long(ny)+1), -1);
    const auto dx = geom.CellSizeArray();
    const auto prob_lo = geom.ProbLoArray();
    const auto prob_hi = geom.ProbHiArray();
    const Real tol = Real(1.e-4);
    const std::array<const char*, 3> names{"x", "y", "z0"};
    auto location = [] (Real x, Real y) {
        std::ostringstream os;
        os << std::setprecision(std::numeric_limits<Real>::max_digits10)
           << "(" << x << ", " << y << ")";
        return os.str();
    };

    std::string line;
    Long lineno = 0, record_total = 0;
    while (std::getline(file, line)) {
        ++lineno;
        if (line.find_first_not_of(" \t\r") == std::string::npos) { continue; }
        auto reject_line = [&] (const std::string& problem) {
            Abort(context + ": line " + std::to_string(lineno) + ": " + problem);
        };
        std::istringstream record(line);
        std::array<std::string, 3> tokens;
        std::string extra;
        if (!(record >> tokens[0] >> tokens[1] >> tokens[2]) || record >> extra) {
            reject_line("expected exactly three numbers: x y z0");
        }
        std::array<Real, 3> point{};
        for (int c = 0; c < 3; ++c) {
            const char* first = tokens[c].c_str();
            char* end = nullptr;
            std::fenv_t saved_fenv;
            if (std::feholdexcept(&saved_fenv) != 0) {
                reject_line("could not suspend floating-point exceptions for input validation");
            }
            errno = 0;
            const double parsed = std::strtod(first, &end);
            const int parse_err_code = errno;
            std::fesetenv(&saved_fenv);
            if (end == first || *end != '\0') {
                reject_line(std::string("invalid number for ") + names[c]);
            }
            if (parse_err_code == ERANGE && (parsed == 0.0 || !std::isfinite(parsed))) {
                reject_line(std::string("number out of range for ") + names[c]);
            }
            if (!std::isfinite(parsed) || (c == 2 && parsed <= 0.0)) {
                reject_line(std::string(names[c]) +
                           (c == 2 ? " must be finite and strictly positive" : " must be finite"));
            }
            if (std::abs(parsed) > double(std::numeric_limits<Real>::max())) {
                reject_line(std::string("number out of range for ") + names[c]);
            }
            point[c] = Real(parsed);
            if (c == 2 && point[c] <= zero) {
                reject_line("z0 must be finite and strictly positive at the model precision");
            }
        }
        ++record_total;
        const Real x = point[0], y = point[1];
        if (x < prob_lo[0]-tol || x > prob_hi[0]+tol ||
            y < prob_lo[1]-tol || y > prob_hi[1]+tol) { continue; }
        const Real ri = std::round((x-prob_lo[0]) / dx[0]);
        const Real rj = std::round((y-prob_lo[1]) / dx[1]);
        if (ri < zero || ri > Real(nx) || rj < zero || rj > Real(ny)) { continue; }
        const int i = static_cast<int>(ri), j = static_cast<int>(rj);
        const Real grid_node_x = prob_lo[0] + i*dx[0];
        const Real grid_node_y = prob_lo[1] + j*dx[1];
        if (std::hypot(x-grid_node_x, y-grid_node_y) >= tol) { continue; }
        const Long node = Long(i) + Long(j)*(Long(nx)+1);
        if (node_line_map[node] >= 0) {
            reject_line("duplicate grid location " + location(grid_node_x, grid_node_y) +
                       ", already supplied on line " + std::to_string(node_line_map[node]));
        }
        node_line_map[node] = lineno;
        if (i < nx && j < ny) { values[Long(i)+Long(j)*nx] = point[2]; }
    }
    if (file.bad()) { Abort(context + ": could not read the complete file"); }
    if (record_total == 0) { Abort(context + ": holds no (x, y, z0) triples"); }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            if (node_line_map[Long(i)+Long(j)*(Long(nx)+1)] < 0) {
                Abort(context + ": missing horizontal model coordinate " +
                      location(prob_lo[0]+i*dx[0], prob_lo[1]+j*dx[1]) +
                      "; domain-wide horizontal coverage is required");
            }
        }
    }
    return values;
}

struct FluxColumnMap
{
    ColumnClamp domain_clamp;
    ColumnClamp grid_clamp;
    Array4<const int> held;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool use_grid_cell (int ii, int jj) const noexcept { return held && held(ii,jj,0) == 0; }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int i (int ii, int jj) const noexcept { return use_grid_cell(ii,jj) ? grid_clamp.i(ii) : domain_clamp.i(ii); }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int j (int ii, int jj) const noexcept { return use_grid_cell(ii,jj) ? grid_clamp.j(jj) : domain_clamp.j(jj); }
};

bool
spans_columns (const Array4<const Real>& a, const Box& b)
{
    return !a || (a.begin[0] <= b.smallEnd(0) && a.end[0] > b.bigEnd(0) &&
                  a.begin[1] <= b.smallEnd(1) && a.end[1] > b.bigEnd(1));
}

ColumnClamp
surf_columns (const Geometry& geom, const IntVect& ng)
{
    Box columns = geom.Domain();
    for (int d = 0; d < 2; ++d) {
        if (geom.isPeriodic(d)) { columns.grow(d, ng[d]); }
    }
    return ColumnClamp(columns);
}

struct LinkedCurrentCells
{
    const MultiFab* earth_current;
    const MultiFab* rotation;
    const iMultiFab* covered;
};

void
stage_face_current (MultiFab& current, int dir, const iMultiFab* land_flag,
                   const ColumnClamp& domain_clamp, Real speed,
                   const LinkedCurrentCells* coupled)
{
    const bool is_masked = (land_flag != nullptr);
    const bool is_linked = (coupled != nullptr);
    const int di = (dir == 0) ? 1 : 0;
    const int dj = (dir == 1) ? 1 : 0;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(current, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto c = current.array(mfi);
        const auto m = is_masked ? land_flag->const_array(mfi) : Array4<const int>{};
        const int km = is_masked ? amrex::lbound(m).z : 0;
        const auto en  = is_linked ? coupled->earth_current->const_array(mfi) : Array4<const Real>{};
        const auto rot = is_linked ? coupled->rotation->const_array(mfi) : Array4<const Real>{};
        const auto cov = is_linked ? coupled->covered->const_array(mfi) : Array4<const int>{};
        ParallelFor(mfi.growntilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            bool moves = true;
            Real sum = zero;
            for (int side = 0; side < 2; ++side) {
                const int ii = domain_clamp.i(i - di * (1 - side));
                const int jj = domain_clamp.j(j - dj * (1 - side));
                moves = moves && (!is_masked || m(ii,jj,km) == 0) &&
                        (!is_linked || cov(ii,jj,0) != 0);
                if (is_linked) {
                    const auto grid_wind = atmsim_earth_wind::rotate_to_grid(en(ii,jj,0,0), en(ii,jj,0,1),
                                                                         rot(ii,jj,0,0), rot(ii,jj,0,1));
                    sum += (dir == 0) ? grid_wind[0] : grid_wind[1];
                }
            }
            c(i,j,k) = !moves ? zero : (is_linked ? half_value * sum : speed);
        });
    }
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void store_mirrored_stress (const Array4<Real>& primary, const Array4<Real>& mirror,
                            int i, int j, int k, Real stress_value,
                            int edge_idx, bool lo_surf, int lo_node, bool hi_surf, int hi_node)
{
    primary(i,j,k) = stress_value;
    if (mirror &&
        (!lo_surf || edge_idx != lo_node) &&
        (!hi_surf || edge_idx != hi_node)) {
        mirror(i,j,k) = stress_value;
    }
}

}

void
SurfaceBoundary::set_immersed_face_params (const int& lev)
{
    if (m_face.coordDir() != 2 ||
        (m_terrain_kind != TerrainKind::BodyForcing && !m_immersed_bldg_flag)) {
        return;
    }
    const auto& face_mask = *m_land_mask_lev[lev][0];
    for (MFIter mfi(*u_scale[lev]); mfi.isValid(); ++mfi) {
        Box bx = mfi.fabbox();
        Box mask_column_box = face_mask.fabbox(mfi.index());
        mask_column_box.setRange(2, bx.smallEnd(2), bx.length(2));
        bx &= mask_column_box;

        const auto mask_arr = face_mask.const_array(mfi);
        const auto sfc_ustar_view = u_scale[lev]->array(mfi);
        const auto conv_vel_arr = w_scale[lev]->array(mfi);
        const auto temp_star_arr = tstar_mf[lev]->array(mfi);
        const auto moist_star_arr = moisture_scale[lev]->array(mfi);
        const auto obukhov_mo_len_arr = mo_len[lev]->array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (mask_arr(i,j,0) != 2) { return; }
            sfc_ustar_view(i,j,k) = zero;
            conv_vel_arr(i,j,k) = zero;
            temp_star_arr(i,j,k) = zero;
            moist_star_arr(i,j,k) = zero;
            obukhov_mo_len_arr(i,j,k) = immersed_neutral_mo_len;
        });
    }
}

void
SurfaceBoundary::define_surface_drift (const int& lev, const MultiFab& xvel, const MultiFab& yvel)
{
    const int klo = m_geom[lev].Domain().smallEnd(2);

    for (int dir = 0; dir < 2; ++dir) {
        const MultiFab& vel = (dir == 0) ? xvel : yvel;
        auto& current = (dir == 0) ? m_surface_drift_x[lev] : m_surface_drift_y[lev];

        BoxList bl = vel.boxArray().boxList();
        for (auto& b : bl) { b.setRange(2, klo); }
        const IntVect ng(vel.nGrowVect()[0], vel.nGrowVect()[1], 0);
        current = std::make_unique<MultiFab>(BoxArray(std::move(bl)), vel.DistributionMap(), 1, ng);
    }
    fill_surface_drift(lev);

    define_relative_winds(lev, xvel, yvel, m_averager.max_k_needed(lev));
}

void
SurfaceBoundary::fill_surface_drift (const int& lev)
{
    MultiFab& surface_current_xcomp = *m_surface_drift_x[lev];
    MultiFab& surface_current_ycomp = *m_surface_drift_y[lev];

    const iMultiFab* land_flag = (lev < static_cast<int>(m_land_mask_lev.size()) &&
                              !m_land_mask_lev[lev].empty()) ? m_land_mask_lev[lev][0] : nullptr;
    const IntVect ng = surface_current_xcomp.nGrowVect() + IntVect(1, 1, 0);
    const ColumnClamp domain_clamp = surf_columns(m_geom[lev], ng);

    const bool coupled = lev < static_cast<int>(m_coupled_drift_east_lev.size()) &&
                         m_coupled_drift_east_lev[lev] && m_coupled_drift_north_lev[lev];
    MultiFab earth_current;
    iMultiFab cover;
    LinkedCurrentCells cells{&earth_current, nullptr, &cover};
    if (coupled) {
        BoxList bl = convert(surface_current_xcomp.boxArray(), IntVect(0)).boxList();
        for (auto& b : bl) { b.setRange(2, 0); }
        const BoxArray ba(std::move(bl));
        const DistributionMapping& dm = surface_current_xcomp.DistributionMap();
        const Periodicity period = m_geom[lev].periodicity();

        earth_current.define(ba, dm, 2, ng);
        earth_current.setVal(zero);
        earth_current.ParallelCopy(*m_coupled_drift_east_lev[lev],  0, 0, 1, IntVect(0), ng, period);
        earth_current.ParallelCopy(*m_coupled_drift_north_lev[lev], 0, 1, 1, IntVect(0), ng, period);
        auto& rotation = m_coupled_frame_lev[lev];
        const MultiFab* rotation_cos_source = (m_coupled_drift_cos_lev[lev] && m_coupled_drift_sin_lev[lev])
                                  ? m_coupled_drift_cos_lev[lev] : nullptr;
        if (!rotation || rotation->boxArray() != ba || rotation->DistributionMap() != dm ||
            m_coupled_frame_src_lev[lev] != rotation_cos_source ||
            (rotation_cos_source && (rotation_cos_source->boxArray() != m_coupled_frame_src_ba_lev[lev] ||
                         rotation_cos_source->DistributionMap() != m_coupled_frame_src_dm_lev[lev]))) {
            rotation = std::make_unique<MultiFab>(ba, dm, 2, ng);
            rotation->setVal(one, 0, 1, ng);
            rotation->setVal(zero, 1, 1, ng);
            if (rotation_cos_source) {
                rotation->ParallelCopy(*m_coupled_drift_cos_lev[lev], 0, 0, 1, IntVect(0), ng, period);
                rotation->ParallelCopy(*m_coupled_drift_sin_lev[lev], 0, 1, 1, IntVect(0), ng, period);
            }
            m_coupled_frame_src_lev[lev] = rotation_cos_source;
            if (rotation_cos_source) {
                m_coupled_frame_src_ba_lev[lev] = rotation_cos_source->boxArray();
                m_coupled_frame_src_dm_lev[lev] = rotation_cos_source->DistributionMap();
            }
        }
        cells.rotation = rotation.get();
        cover.define(ba, dm, 1, ng);
        cover.setVal(0);
        if (m_coupled_drift_covered_lev[lev]) {
            cover.ParallelCopy(*m_coupled_drift_covered_lev[lev], 0, 0, 1, IntVect(0), ng, period);
        }
    }

    stage_face_current(surface_current_xcomp, 0, land_flag, domain_clamp, m_surface_drift_const[0],
                      coupled ? &cells : nullptr);
    stage_face_current(surface_current_ycomp, 1, land_flag, domain_clamp, m_surface_drift_const[1],
                      coupled ? &cells : nullptr);
}

void
SurfaceBoundary::define_relative_winds (const int& lev, const MultiFab& xvel,
                                          const MultiFab& yvel, int top_face_k)
{
    m_rel_k_upper[lev] = top_face_k;
    for (int dir = 0; dir < 2; ++dir) {
        const MultiFab& vel = (dir == 0) ? xvel : yvel;
        auto& rel = (dir == 0) ? m_rel_u_wind[lev] : m_rel_v_wind[lev];
        BoxList bl = vel.boxArray().boxList();
        for (auto& b : bl) { b.setBig(2, amrex::max(b.smallEnd(2), amrex::min(b.bigEnd(2), top_face_k))); }
        rel = std::make_unique<MultiFab>(BoxArray(std::move(bl)), vel.DistributionMap(), 1,
                                         vel.nGrowVect());
    }
    m_rel_source_ba[lev] = xvel.boxArray();
}

void
SurfaceBoundary::assemble_relative_winds (const int& lev, const MultiFab& xvel,
                                         const MultiFab& yvel)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_rel_u_wind[lev] && m_rel_source_ba[lev] == xvel.boxArray() &&
        m_rel_u_wind[lev]->DistributionMap() == xvel.DistributionMap(),
        "The surface current was defined for another layout of this level's velocities.");

    if (m_averager.max_k_needed_varies()) {
        const int top_face_k = m_averager.max_k_needed(lev);
        if (top_face_k > m_rel_k_upper[lev]) { define_relative_winds(lev, xvel, yvel, top_face_k); }
    }

    const int klo = m_geom[lev].Domain().smallEnd(2);

    for (int dir = 0; dir < 2; ++dir) {
        const MultiFab& vel     = (dir == 0) ? xvel : yvel;
        const MultiFab& current = (dir == 0) ? *m_surface_drift_x[lev] : *m_surface_drift_y[lev];
        MultiFab&       rel     = (dir == 0) ? *m_rel_u_wind[lev] : *m_rel_v_wind[lev];
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(rel, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto v = vel.const_array(mfi);
            const auto c = current.const_array(mfi);
            const auto r = rel.array(mfi);
            ParallelFor(mfi.growntilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                r(i,j,k) = v(i,j,k) - c(i,j,klo);
            });
        }
    }
}

void
SurfaceBoundary::update_coupled_surface_drift (const int& lev,
                                              const MultiFab& u_drift,
                                              const MultiFab& v_drift,
                                              const iMultiFab* covered,
                                              const MultiFab* grid_angle_cos,
                                              const MultiFab* rot_sin_mf)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_use_surface_drift && lev < static_cast<int>(m_surface_drift_x.size()) &&
        m_surface_drift_x[lev],
        "The coupled surface current was set on a level made before set_coupled_drift_active.");

    m_coupled_drift_east_lev[lev]    = &u_drift;
    m_coupled_drift_north_lev[lev]   = &v_drift;
    m_coupled_drift_covered_lev[lev] = covered;
    m_coupled_drift_cos_lev[lev]     = grid_angle_cos;
    m_coupled_drift_sin_lev[lev]     = rot_sin_mf;
    fill_surface_drift(lev);
}

void
SurfaceBoundary::refresh_fluxes (const int& lev,
                             const double& time_from_origin,
                             const double& elapsed_low_time,
                             MultiFab& state_working,
                             const std::unique_ptr<MultiFab>& z_phys_nd,
                             const std::unique_ptr<MultiFab>& wall_dist_mf,
                             int max_iters)
{
    BL_PROFILE("SurfaceBoundary::refresh_fluxes()");
    auto clear_failure = [this] () {
        auto* failure = m_convert_failure.dataPtr();
        ParallelFor(1, [=] AMREX_GPU_DEVICE (int) noexcept
        {
            *failure = atmsim_surface_temperature::ConvertFaultRecord{};
        });
    };
    auto* failure_record_ptr = m_convert_failure.dataPtr();

    const bool zlo = (int) m_face == Orientation::zlo();
    const bool has_sst_skin = zlo && !m_sea_lev[lev].empty() && m_sea_lev[lev][0];
    const bool has_surf_sst = zlo && m_use_forcing_sea;
    const bool has_kelvin_input = surf_theta_is_fixed &&
        (theta_method == ThetaMethod::FIXED_SURF_THETA ||
         flux_method == FluxMethod::BULK_TRANSFER);
    const bool has_linked_sst = zlo && lev < static_cast<int>(m_coupled_sea_lev.size()) &&
                                 m_coupled_sea_lev[lev];
    const bool has_land_temp_convert =
        zlo && m_has_land_model_tsurf && m_use_land_model_skin_temp;
    const bool has_skin_kelvin = zlo && lev < static_cast<int>(m_skin_temp_lev.size()) &&
                                     m_skin_temp_lev[lev];
    const bool temperature_check_on = has_sst_skin || has_surf_sst ||
        has_kelvin_input || has_linked_sst || has_land_temp_convert ||
        has_skin_kelvin;
    const bool humidity_check_on = moisture_active;
    if (temperature_check_on || humidity_check_on) {
        clear_failure();
    }
    if (has_sst_skin) {
        fill_tsurf_from_sea_and_skin(lev, elapsed_low_time, state_working, z_phys_nd,
                                    failure_record_ptr);
    }
    if (has_surf_sst) {
        fill_tsurf_from_forcing_sea(lev, time_from_origin, state_working, z_phys_nd, failure_record_ptr);
    }

    if (theta_method == ThetaMethod::FIXED_SURF_THETA) {
        update_surf_theta(time_from_origin);
    }
    if (has_kelvin_input) {
        fill_tsurf_from_absolute(lev, time_from_origin, state_working, z_phys_nd,
                                      failure_record_ptr);
    }

    if (zlo) {
        fill_tsurf_from_coupled_sea(lev, state_working, z_phys_nd, failure_record_ptr);
    }

    if (zlo && m_has_land_model_tsurf) {
        get_land_model_tsurf(lev, state_working, z_phys_nd, failure_record_ptr);
    }

    if (has_skin_kelvin) {
        fill_tsurf_from_skin_temp(lev, state_working, z_phys_nd, failure_record_ptr);
    }

    if (!humidity_check_on && temperature_check_on) {
        atmsim_surface_temperature::halt_on_conversion_fault(
            "SurfaceBoundary temperature update", lev, m_convert_failure.dataValue());
    }

    if (humidity_check_on) {
        fill_qsurf_saturated(lev, state_working, z_phys_nd, failure_record_ptr);
    }

    fill_plane_edges(lev, *temp_surf[lev]);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_use_surface_drift ||
        (m_averager.get_input_ptr(lev, 0) == m_rel_u_wind[lev].get() &&
         m_averager.get_input_ptr(lev, 1) == m_rel_v_wind[lev].get()),
        "The surface-layer averages do not read the wind relative to the surface current: "
        "call update_mean_ptrs before refresh_fluxes.");

    m_averager.do_plane_averages(lev);

    if (zlo && moisture_active &&
        lev < static_cast<int>(m_skin_temp_lev.size()) && m_skin_temp_lev[lev] &&
        lev < static_cast<int>(m_skin_humidity_lev.size()) && m_skin_humidity_lev[lev]) {
        fill_qsurf_from_skin_humidity(lev, state_working, z_phys_nd, failure_record_ptr);
        fill_plane_edges(lev, *surface_moisture[lev]);
    }

    if (humidity_check_on) {
        atmsim_surface_temperature::halt_on_conversion_fault(
            "SurfaceBoundary surface humidity update", lev, m_convert_failure.dataValue());
    }

    if (flux_method == FluxMethod::MOST_FLUX ||
        flux_method == FluxMethod::ROTATED_FLUX) {
        bool on_land = true;
        bool cons_vapor_flux = ( (moist_method == MoistMethod::FIXED_MOIST_FLUX) ||
                            (moist_method == MoistMethod::ADIABATIC) );
        if (m_terrain_kind != TerrainKind::EB) {
            if (theta_method == ThetaMethod::FIXED_THETA_FLUX) {
                if (land_roughness_is_static()) {
                    fixed_rough_flux similarity_flux(boundary_temp_flux, boundary_moist_flux, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_land");
                }
            } else if (theta_method == ThetaMethod::FIXED_SURF_THETA) {
                if (land_roughness_is_static()) {
                    fixed_rough_temp similarity_flux(boundary_temp_flux, boundary_moist_flux, cons_vapor_flux,
                                           m_face.coordDir(), m_face.isLow());
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_land");
                }
            } else if ((theta_method == ThetaMethod::ADIABATIC) &&
                       (moist_method == MoistMethod::ADIABATIC)) {
                if (land_roughness_is_static()) {
                    adiabatic similarity_flux(boundary_temp_flux, boundary_moist_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_land");
                }
            } else {
                amrex::Abort("Unknown value for theta_method");
            }
        } else {
            if (theta_method == ThetaMethod::FIXED_THETA_FLUX) {
                if (rough_method_land == RoughMethod::FIXED_Z0) {
                    prescribed_flux_model similarity_flux(boundary_temp_flux, boundary_moist_flux, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_land");
                }
            } else if (theta_method == ThetaMethod::FIXED_SURF_THETA) {
                if (rough_method_land == RoughMethod::FIXED_Z0) {
                    temp_driven_flux_model similarity_flux(boundary_temp_flux, boundary_moist_flux, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_land");
                }
            } else if ((theta_method == ThetaMethod::ADIABATIC) &&
                       (moist_method == MoistMethod::ADIABATIC)) {
                if (rough_method_land == RoughMethod::FIXED_Z0) {
                    adiabatic_flux_model similarity_flux(boundary_temp_flux, boundary_moist_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_land");
                }
            } else {
                amrex::Abort("Unknown value for theta_method");
            }
        }
    }

    if (m_has_land_model_fluxes) {
        derive_face_params_from_land_model_fluxes(lev, state_working);
    }

    if ((flux_method == FluxMethod::MOST_FLUX ||
         flux_method == FluxMethod::ROTATED_FLUX) &&
        m_terrain_kind != TerrainKind::EB) {
        bool on_land = false;
        bool cons_vapor_flux = (moist_method == MoistMethod::FIXED_MOIST_FLUX);
        if (rough_method_sea == RoughMethod::WAVE_MODEL_ROUGH &&
            (!m_wave_height_lev[lev] || !m_wave_length_lev[lev])) {
            amrex::Abort("sim.most.roughness_type_sea = wave_coupled needs the wave height and "
                         "terrain_wave_spacing from a wave model, which nothing supplies at level " +
                         std::to_string(lev) + ": run ATMSIM coupled to WW3 through COASTER, "
                         "which supplies them at level 0 only");
        }
            if (theta_method == ThetaMethod::FIXED_THETA_FLUX) {
                if (rough_method_sea == RoughMethod::FIXED_Z0) {
                    fixed_rough_flux similarity_flux(boundary_temp_flux, boundary_moist_flux, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::STRESS_SCALED) {
                    ustar_scaled_rough_flux similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                    ustar_scale_coeff, smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::DEPTH_STRESS_SCALED) {
                    depth_scaled_rough_flux similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                        depth, smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::SPEED_DRAG) {
                    viscous_ustar_rough_flux similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                   smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::WAVE_MODEL_ROUGH) {
                    wave_field_rough_flux similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                        smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_sea");
                }

            } else if (theta_method == ThetaMethod::FIXED_SURF_THETA) {
                if (rough_method_sea == RoughMethod::FIXED_Z0) {
                    fixed_rough_temp similarity_flux(boundary_temp_flux, boundary_moist_flux, cons_vapor_flux,
                                           m_face.coordDir(), m_face.isLow());
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::STRESS_SCALED) {
                    ustar_scaled_rough_temp similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                    ustar_scale_coeff, smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::DEPTH_STRESS_SCALED) {
                    depth_scaled_rough_temp similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                        depth, smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::SPEED_DRAG) {
                    viscous_ustar_rough_temp similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                   smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::WAVE_MODEL_ROUGH) {
                    wave_field_rough_temp similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                        smooth_flow_limit, cons_vapor_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_sea");
                }

            } else if ((theta_method == ThetaMethod::ADIABATIC) &&
                    (moist_method == MoistMethod::ADIABATIC)) {
                if (rough_method_sea == RoughMethod::FIXED_Z0) {
                    adiabatic similarity_flux(boundary_temp_flux, boundary_moist_flux);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::STRESS_SCALED) {
                    adiabatic_ustar_scaled similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                 ustar_scale_coeff, smooth_flow_limit);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::DEPTH_STRESS_SCALED) {
                    adiabatic_depth_scaled similarity_flux(boundary_temp_flux, boundary_moist_flux,
                                                     depth, smooth_flow_limit);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::SPEED_DRAG) {
                    adiabatic_viscous_ustar similarity_flux(boundary_temp_flux, boundary_moist_flux, smooth_flow_limit);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else if (rough_method_sea == RoughMethod::WAVE_MODEL_ROUGH) {
                    adiabatic_wave_field similarity_flux(boundary_temp_flux, boundary_moist_flux, smooth_flow_limit);
                    iterate_fluxes(lev, max_iters, state_working, similarity_flux, on_land);
                } else {
                    amrex::Abort("Unknown value for rough_method_sea");
                }
            } else {
                amrex::Abort("Unknown value for theta_method");
            }
    }

    if (flux_method == FluxMethod::USER_SPEC || flux_method == FluxMethod::SEA_FLUX) {
        if (m_use_forcing_fluxes) {
            update_forcing_time_idx(time_from_origin);
            forcing_t_flux = interpolate_forcing_series(time_from_origin, 2);
            forcing_q_flux = interpolate_forcing_series(time_from_origin, 3);
            forcing_u_scale = interpolate_forcing_series(time_from_origin, 4);

            amrex::Print() << " ABLMOST: Interpolating SHF and LHF at time "
                        << time_from_origin
                        << ": SHF = " << forcing_t_flux
                        << " (W/m^2) LHF = " << forcing_q_flux
                        << " (W/m^2) TAU = " << forcing_u_scale
                        << " (m^2/s^2)" << std::endl;

            set_forcing_params_from_file(lev, state_working, forcing_t_flux, forcing_q_flux, forcing_u_scale);
        } else if (input_rho_surf > 0) {
            surf_rho_given = true;
            u_scale[lev]->setVal(std::sqrt(input_rho_surf) * input_u_scale);
            tstar_mf[lev]->setVal(input_rho_surf * input_t_scale);
            moisture_scale[lev]->setVal(input_rho_surf * input_q_scale);
        } else {
            u_scale[lev]->setVal(input_u_scale);
            tstar_mf[lev]->setVal(input_t_scale);
            moisture_scale[lev]->setVal(input_q_scale);
        }
    }

    set_immersed_face_params(lev);

    if (m_refresh_k_rans) {
        const bool use_ref_potential = (theta_ref_scale > 0);
        const Real inv_potential_ref = one / amrex::max(theta_ref_scale, std::numeric_limits<Real>::min());
        const Real l_inv_potential0  = (use_ref_potential) ? inv_potential_ref : one;
        const Real l_inv_cmu_sq    = inv_cmu_squared;
        const bool l_vapor_buoy  = m_k_humid_buoyancy;
        const int klo = m_geom[lev].Domain().smallEnd(2);
        IntVect ng = u_scale[lev]->nGrowVect(); ng[2] = 0;

        for (MFIter mfi(state_working); mfi.isValid(); ++mfi)
        {
            Box padded_avg_box = mfi.tilebox(IntVect(0),ng);

            if (padded_avg_box.smallEnd(2) != klo) { continue; }

            padded_avg_box.makeSlab(2,klo);
            padded_avg_box &= state_working.fabbox(mfi.index());
            padded_avg_box &= wall_dist_mf->fabbox(mfi.index());
            if (padded_avg_box.isEmpty()) { continue; }

            auto cell_state_arr = state_working.array(mfi);
            const auto& sfc_ustar_view = u_scale[lev]->const_array(mfi);
            const auto& temp_star_arr = tstar_mf[lev]->const_array(mfi);
            const auto& moist_star_arr = moisture_scale[lev]->const_array(mfi);
            const auto& wall_dist_arr   = wall_dist_mf->const_array(mfi);

            ParallelFor(padded_avg_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                Real rho = cell_state_arr(i,j,k,ConsDensity_comp);
                Real buoy_scale  = temp_star_arr(i,j,0);
                Real cell_potential = cell_state_arr(i,j,k,RhoPotTemp_comp) / rho;
                if (l_vapor_buoy) {
                    const Real qv = cell_state_arr(i,j,k,RhoMoist1_comp) / rho;
                    buoy_scale  = temp_star_arr(i,j,0) * (one + virtual_temp_coef * qv) + virtual_temp_coef * cell_potential * moist_star_arr(i,j,0);
                    cell_potential = cell_potential * (one + virtual_temp_coef * qv);
                }
                if (buoy_scale < -1e-8) {
                    Real B = -GRAVITY_ACCEL * l_inv_potential0 * sfc_ustar_view(i,j,0) * buoy_scale;
                    if (!use_ref_potential) {
                        if (l_vapor_buoy) { B /= cell_potential; }
                        else { B *= cell_state_arr(i,j,k,ConsDensity_comp) / cell_state_arr(i,j,k,RhoPotTemp_comp); }
                    }

                    cell_state_arr(i,j,k,RhoTurbEnergy_comp) = rho * l_inv_cmu_sq *
                        std::pow(
                            sfc_ustar_view(i,j,0) * sfc_ustar_view(i,j,0) * sfc_ustar_view(i,j,0)
                            + VON_KARMAN * B * wall_dist_arr(i,j,k),
                        two/three);
                } else {
                    cell_state_arr(i,j,k,RhoTurbEnergy_comp) = rho * l_inv_cmu_sq * sfc_ustar_view(i,j,0) * sfc_ustar_view(i,j,0);
                }
            });
        }
    }

    if (use_ext_model && !ext_model_fluxes && m_ext_model->surf_fields_ready()) {
        for (MFIter mfi(*u_scale[lev]); mfi.isValid(); ++mfi)
        {
            Box gtbx = mfi.growntilebox();
            const ColumnClamp col(mfi.validbox());

            auto sfc_ustar_view = u_scale[lev]->array(mfi);
            auto temp_star_arr = tstar_mf[lev]->array(mfi);
            auto moist_star_arr = moisture_scale[lev]->array(mfi);
            auto obukhov_mo_len_arr   = mo_len[lev]->array(mfi);

            auto land_cell_mask_arr = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                     Array4<int> {};

            auto land_heat_scale_arr = Array4<Real> {};
            auto land_moist_scale_arr = Array4<Real> {};
            auto land_fric_vel_arr = Array4<Real> {};
            auto land_mo_len_arr  = Array4<Real> {};
            if (use_ext_model) {
                auto mf = m_ext_model->lookup_field("temp_star", lev);
                land_heat_scale_arr = (mf) ? mf->array(mfi) : Array4<Real> {};
                mf = m_ext_model->lookup_field("moist_star", lev);
                land_moist_scale_arr = (mf) ? mf->array(mfi) : Array4<Real> {};
                mf = m_ext_model->lookup_field("ustar", lev);
                land_fric_vel_arr = (mf) ? mf->array(mfi) : Array4<Real> {};
                mf = m_ext_model->lookup_field("mo_len", lev);
                land_mo_len_arr = (mf) ? mf->array(mfi) : Array4<Real> {};
            }

            ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (land_cell_mask_arr(i,j,0) == 1) {
                    const int li = col.i(i);
                    const int lj = col.j(j);
                    if (land_heat_scale_arr) temp_star_arr(i,j,k) = land_heat_scale_arr(li,lj,0);
                    if (land_moist_scale_arr) moist_star_arr(i,j,k) = land_moist_scale_arr(li,lj,0);
                    if (land_fric_vel_arr) sfc_ustar_view(i,j,k) = land_fric_vel_arr(li,lj,0);
                    if (land_mo_len_arr)  obukhov_mo_len_arr(i,j,k)   = land_mo_len_arr(li,lj,0);
                }
            });
        }

    }

    if (m_terrain_kind == TerrainKind::EB || m_face.coordDir() == 2) {
        fill_plane_edges(lev, *u_scale[lev]);
        if (m_include_w_scale) { fill_plane_edges(lev, *w_scale[lev]); }
        fill_plane_edges(lev, *tstar_mf[lev]);
        fill_plane_edges(lev, *moisture_scale[lev]);
        fill_plane_edges(lev, *mo_len[lev]);
        fill_plane_edges(lev, *temp_surf[lev]);
        fill_plane_edges(lev, *surface_moisture[lev]);
        if (m_var_roughness || m_has_land_model_fluxes || flux_method == FluxMethod::BULK_TRANSFER) {
            fill_plane_edges(lev, z_0[lev]);
        }
    } else {
        fill_lateral_param_ghosts(lev);
    }
}

void
SurfaceBoundary::fill_plane_edges (const int& lev, MultiFab& mf)
{
    if (m_terrain_kind == TerrainKind::EB) {
        mf.FillBoundary(m_geom[lev].periodicity());
    } else if (m_face.coordDir() != 2) {
        fill_lateral_param_ghosts(lev, &mf);
    } else {
        m_plane_edges[lev].fill(mf, m_geom[lev].periodicity());
        m_plane_edges[lev].fix_outside_domain(mf, m_geom[lev]);
    }
}

void
SurfaceBoundary::set_land_rough (int lev, const MultiFab& rough_profiles)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(land_roughness_is_static(),
        "SurfaceBoundary::set_land_rough needs most.roughness_type_land = constant or "
        "vegetation_table");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_face.coordDir() == 2 && m_face.isLow() &&
                                     m_terrain_kind != TerrainKind::EB,
        "SurfaceBoundary::set_land_rough is defined for the planar z-low face only");
    AMREX_ALWAYS_ASSERT(lev < static_cast<int>(z_0.size()) && z_0[lev].ok());
    AMREX_ALWAYS_ASSERT(rough_profiles.nComp() == 1 && rough_profiles.boxArray().ixType().cellCentered());

    const IntVect ng = z_0[lev].nGrowVect();
    MultiFab roughness_new(z_0[lev].boxArray(), z_0[lev].DistributionMap(), 1, ng);
    roughness_new.setVal(Real(-1.0));
    roughness_new.ParallelCopy(rough_profiles, 0, 0, 1, rough_profiles.nGrowVect(), ng);

    for (MFIter mfi(z_0[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.growntilebox(ng);
        const auto src = roughness_new.const_array(mfi);
        const auto dst = z_0[lev].array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (src(i, j, k) > Real(0.0)) { dst(i, j, k) = src(i, j, k); }
        });
    }
    fill_plane_edges(lev, z_0[lev]);
    check_ref_height_vs_roughness(lev);
}

Real
SurfaceBoundary::sfc_sum_reduce (const int& lev, const MultiFab& mf, int comp) const
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_face.coordDir() == 2,
        "SurfaceBoundary::sfc_sum_reduce is only defined for a surface layer on a z face");
    if (m_terrain_kind == TerrainKind::EB) {
        return sumToLine(mf, comp, 1, m_geom[lev].Domain(), 2)[0];
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mf.boxArray().ixType().cellCentered(),
        "SurfaceBoundary::sfc_sum_reduce is only defined for a cell-centered planar MultiFab");
    const SurfaceProjector& pb = m_plane_edges[lev];
    MultiFab surf_copy(pb.surf_boxes(), pb.surf_dm(), 1, 0);
    pb.collect_surface(mf, surf_copy, comp, 0, 1);
    return surf_copy.sum(0);
}

void
SurfaceBoundary::update_forcing_time_idx (const Real& time_from_origin)
{
    if (sfc.empty() || sfc[0].size() < 2) { return; }

    Real t1 = sfc[0][forcing_time_idx+1];
    while (time_from_origin >= t1)
    {
        int old_time_idx = forcing_time_idx;
        forcing_time_idx = std::min(forcing_time_idx + 1, int(sfc[0].size() - 2));
        t1 = sfc[0][forcing_time_idx+1];
        if (old_time_idx == forcing_time_idx) {
            break;
        }
    }
}

Real
SurfaceBoundary::interpolate_forcing_series (const Real& time_from_origin,
                                      int col) const
{
    if (sfc.empty() || sfc[0].empty()) { return zero; }
    if (sfc[0].size() == 1) { return sfc[col][0]; }

    const Real t0 = sfc[0][forcing_time_idx];
    const Real t1 = sfc[0][forcing_time_idx+1];
    const Real x0 = sfc[col][forcing_time_idx];
    const Real x1 = sfc[col][forcing_time_idx+1];

    if (time_from_origin < t0) {
        return x0;
    }

    if (t0 == t1 || time_from_origin > t1) {
        return x1;
    }

    const Real dt = (time_from_origin - t0) / (t1 - t0);
    return x0 + (x1 - x0) * dt;
}

template <typename FluxSolver>
void
SurfaceBoundary::iterate_fluxes (const int& lev,
                              const int& max_iters,
                              MultiFab&  ,
                              const FluxSolver& similarity_flux,
                              bool on_land)
{
    FluxSolver flux_solver = similarity_flux;
    flux_solver.set_stab_fns(m_stability);

    const auto *const temp_avg_ptr      = m_averager.get_layer_mean(lev,3);
    const auto *const mixr_avg_ptr     = m_averager.get_layer_mean(lev,4);
    const auto *const virt_avg_ptr     = m_averager.get_layer_mean(lev,5);
    const auto *const speed_avg_ptr     = m_averager.get_layer_mean(lev,6);
    const auto *const xw_mag_avg = m_averager.get_layer_mean(lev,7);
    const auto *const yw_mag_avg = m_averager.get_layer_mean(lev,8);
    const auto *const ref_height_ptr    = m_averager.get_ref_height(lev);
    const bool l_use_cutcell = (m_terrain_kind == TerrainKind::EB);

    const int dir = m_face.coordDir();
    int sm_index = 0;
    if (m_face.isLow()) {
        sm_index = m_geom[lev].Domain().smallEnd(dir);
    } else {
        sm_index = m_geom[lev].Domain().bigEnd(dir);
    }

    for (MFIter mfi(*m_land_mask_lev[lev][0]); mfi.isValid(); ++mfi)
    {
        Box vbx = mfi.validbox();
        const Box tbx = mfi.tilebox();
        Box gtbx = mfi.growntilebox();

        if (dir != 2 || l_use_cutcell) {
            gtbx.setSmall(2, m_geom[lev].Domain().smallEnd(2));
            gtbx.setBig(2, m_geom[lev].Domain().bigEnd(2));
        }

        const bool is_surface_owner = l_use_cutcell || dir != 2 ||
            m_plane_edges[lev].has_surface_source(mfi.index());
        if (!is_surface_owner) {
            continue;
        }

        if (dir != 2) {
            if (m_face.isLow()) {
                if (vbx.smallEnd(dir) != sm_index ||
                    tbx.smallEnd(dir) != sm_index) {
                    continue;
                }
            } else {
                if (vbx.bigEnd(dir) != sm_index ||
                    tbx.bigEnd(dir) != sm_index) {
                    continue;
                }
            }
        }

        if (m_face.isLow()) {
            gtbx.setSmall(dir, sm_index);
            gtbx.setBig(dir, sm_index);
        } else {
            gtbx.setSmall(dir, sm_index);
            gtbx.setBig(dir, sm_index);
        }

        if (!l_use_cutcell && dir == 2) {
            gtbx.makeSlab(2, sm_index);
        } else {
            gtbx.setBig(2, m_geom[lev].Domain().bigEnd(2));
        }

        gtbx &= u_scale[lev]->fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        const ColumnClamp col(vbx);

        auto sfc_ustar_view = u_scale[lev]->array(mfi);
        auto temp_star_arr = tstar_mf[lev]->array(mfi);
        auto moist_star_arr = moisture_scale[lev]->array(mfi);
        auto temp_surf_arr = temp_surf[lev]->array(mfi);
        auto vapor_surf_arr = surface_moisture[lev]->array(mfi);
        auto obukhov_mo_len_arr   = mo_len[lev]->array(mfi);

        const auto temp_mean_arr   = temp_avg_ptr->array(mfi);
        const auto virt_temp_arr  = virt_avg_ptr->array(mfi);
        const auto vapor_mean_arr  = mixr_avg_ptr->array(mfi);
        const auto speed_mean_arr  = speed_avg_ptr->array(mfi);
        const auto yw_avg_arr = (dir == 0) ? yw_mag_avg->array(mfi) : Array4<Real>{};
        const auto xw_avg_arr = (dir == 1) ? xw_mag_avg->array(mfi) : Array4<Real>{};
        const auto ref_dist_arr = ref_height_ptr->array(mfi);

        const auto dir_speed_avg_arr = ((dir == 0) ? yw_avg_arr : ((dir == 1) ? xw_avg_arr : speed_mean_arr));
        const auto rough_arr   = z_0[lev].array(mfi);

        const auto conv_vel_arr = (m_include_w_scale) ? w_scale[lev].get()->array(mfi) : Array4<Real> {};
        const auto pbl_height_arr   = (m_include_w_scale) ? bl_height[lev].get()->array(mfi) : Array4<Real> {};

        const auto wave_height_arr = (m_wave_height_lev[lev]) ? m_wave_height_lev[lev]->array(mfi) : Array4<Real> {};
        const auto wave_length_arr = (m_wave_length_lev[lev]) ? m_wave_length_lev[lev]->array(mfi) : Array4<Real> {};
        const auto eddy_diff_arr   = (m_eddy_diff_lev[lev]) ? m_eddy_diff_lev[lev]->array(mfi) : Array4<Real> {};

        auto land_cell_mask_arr    = (m_land_mask_lev[lev][0])    ? m_land_mask_lev[lev][0]->array(mfi) :
                                                       Array4<int> {};

        const auto flag_arr = (l_use_cutcell) ? m_eb_objects[lev]->get_readonly_eb_factory()->getMultiEBCellFlagFab()[mfi].const_array() : Array4<const EBCellFlag>{};

        const bool use_land_fluxes = on_land && m_has_land_model_fluxes &&
                                    dir == 2 && m_face.isLow();
        const SurfaceFluxBundle land_flux = (use_land_fluxes) ? get_land_model_flux_view(lev, mfi)
                                                          : SurfaceFluxBundle{};

        if (!l_use_cutcell) {
            ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const bool run_land_iter = ( on_land && land_cell_mask_arr(i,j,0) == 1 &&
                                           !(use_land_fluxes && land_flux.valid(col.i(i), col.j(j))) );
                const bool run_sea_iter  = (!on_land && land_cell_mask_arr(i,j,0) == 0 );
                if (run_land_iter || run_sea_iter)
                {
                    flux_solver.solve_flux_iteratively(i, j, k, max_iters,
                                           ref_dist_arr,
                                           rough_arr,
                                           dir_speed_avg_arr, temp_mean_arr, virt_temp_arr, vapor_mean_arr,
                                           sfc_ustar_view,
                                           conv_vel_arr,
                                           temp_star_arr, moist_star_arr,
                                           temp_surf_arr, vapor_surf_arr, obukhov_mo_len_arr,
                                           pbl_height_arr,
                                           wave_height_arr, wave_length_arr, eddy_diff_arr);
                }
            });
        } else {
            if (std::is_same<FluxSolver, adiabatic_flux_model>::value ||
                std::is_same<FluxSolver, temp_driven_flux_model>::value ||
                std::is_same<FluxSolver, prescribed_flux_model>::value) {
                ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    const bool run_land_iter = ( on_land && land_cell_mask_arr(i,j,0) == 1 &&
                                               !(use_land_fluxes && land_flux.valid(col.i(i), col.j(j))) );
                    const bool run_sea_iter  = (!on_land && land_cell_mask_arr(i,j,0) == 0 );
                    if (run_land_iter || run_sea_iter)
                    {
                        if (flag_arr(i,j,k).isSingleValued()) {
                            flux_solver.solve_flux_iteratively(i, j, k, max_iters,
                                                   ref_dist_arr,
                                                   rough_arr,
                                                   speed_mean_arr, temp_mean_arr, virt_temp_arr, vapor_mean_arr,
                                                   sfc_ustar_view,
                                                   conv_vel_arr,
                                                   temp_star_arr, moist_star_arr,
                                                   temp_surf_arr, vapor_surf_arr, obukhov_mo_len_arr,
                                                   pbl_height_arr,
                                                   wave_height_arr, wave_length_arr, eddy_diff_arr);
                        }
                    }
                });
            } else {
                amrex::Abort("FluxSolver type not supported for EB");
            }
        }
    }
}

void
SurfaceBoundary::fill_lateral_param_ghosts (const int& lev,
                                                     MultiFab* chosen_field)
{
    const int dir = m_face.coordDir();
    AMREX_ALWAYS_ASSERT(dir < 2);

    const iMultiFab& face_mask = *m_land_mask_lev[lev][0];
    const int boundary_plane_index = m_face.isLow()
        ? m_geom[lev].Domain().smallEnd(dir)
        : m_geom[lev].Domain().bigEnd(dir);
    const auto& mask_layout = face_mask.boxArray();

    IntVect period = m_geom[lev].periodicity().intVect();
    period[dir] = 0;
    const Periodicity tangent_periodicity(period);

    Vector<MultiFab*> fields;
    if (chosen_field) {
        fields.push_back(chosen_field);
    } else {
        const Vector<MultiFab*> surf_field_list{
            u_scale[lev].get(), tstar_mf[lev].get(), moisture_scale[lev].get(), mo_len[lev].get(),
            temp_surf[lev].get(), surface_moisture[lev].get(), bl_height[lev].get(),
            near_surf_source[lev].get()};
        for (MultiFab* field : surf_field_list) {
            if (field) { fields.push_back(field); }
        }
        if (m_include_w_scale && w_scale[lev]) { fields.push_back(w_scale[lev].get()); }
    }

    for (MultiFab* field : fields) {
        BoxList face_boxes;
        Vector<int> face_rank_list;
        Vector<int> src_idxs;
        const auto& forcing_grid_ba = field->boxArray();
        const auto& src_rank_map = field->DistributionMap().ProcessorMap();
        for (int ibox = 0; ibox < mask_layout.size(); ++ibox) {
            const Box& mask_piece = mask_layout[ibox];
            const bool face_owned_here = m_face.isLow()
                ? mask_piece.smallEnd(dir) == boundary_plane_index
                : mask_piece.bigEnd(dir) == boundary_plane_index;
            if (!face_owned_here) { continue; }

            face_boxes.push_back(forcing_grid_ba[ibox]);
            face_rank_list.push_back(src_rank_map[ibox]);
            src_idxs.push_back(ibox);
        }
        if (face_boxes.isEmpty()) { continue; }

        BoxArray face_grid(std::move(face_boxes));
        DistributionMapping face_owner_map(std::move(face_rank_list));
        MultiFab face_sample_field(face_grid, face_owner_map, 1, field->nGrowVect());

        for (MFIter face_mfi(face_sample_field, false); face_mfi.isValid(); ++face_mfi) {
            const int packed_fab_index = face_mfi.index();
            const int src_idx = src_idxs[packed_fab_index];
            const auto src = field->const_array(src_idx);
            const auto dst = face_sample_field.array(face_mfi);
            Box src_region = field->boxArray()[src_idx];
            src_region.grow(field->nGrowVect());
            const Box overlap_box = face_mfi.fabbox() & src_region;
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                !overlap_box.isEmpty(),
                "Temporary surface-layer source copy has no valid overlap.");
            ParallelFor(overlap_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                dst(i,j,k) = src(i,j,k);
            });
        }
        Gpu::streamSynchronize();

        face_sample_field.FillBoundary(tangent_periodicity);

        for (MFIter face_mfi(face_sample_field, false); face_mfi.isValid(); ++face_mfi) {
            const int packed_fab_index = face_mfi.index();
            const int src_idx = src_idxs[packed_fab_index];
            const auto src = face_sample_field.const_array(face_mfi);
            const auto dst = field->array(src_idx);
            Box src_region = field->boxArray()[src_idx];
            src_region.grow(field->nGrowVect());
            const Box overlap_box = face_mfi.fabbox() & src_region;
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                !overlap_box.isEmpty(),
                "Mapped surface-layer ghost copy has no valid overlap with its source FAB.");
            ParallelFor(overlap_box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                dst(i,j,k) = src(i,j,k);
            });
        }
    }
    Gpu::streamSynchronize();
}


void
SurfaceBoundary::impose_SurfaceBoundary_bcs (const int& lev,
                                       Vector<const MultiFab*> mfs,
                                       Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                                       MultiFab* x_theta_flux,
                                       MultiFab* y_theta_flux,
                                       MultiFab* z_theta_flux,
                                       MultiFab* x_vapor_flux,
                                       MultiFab* y_vapor_flux,
                                       MultiFab* z_vapor_flux,
                                       const MultiFab* z_phys_mf,
                                       MultiFab* mf_face_flux_out)
{
    if (flux_method == FluxMethod::MOST_FLUX) {
        amrex::Real min_speed = similarity_min_speed;
        const Box& domain = m_geom[lev].Domain();
        min_wind_flux flux_evaluator(min_speed, m_face.isLow(),
                             domain.smallEnd(2), domain.bigEnd(2));
        compute_SurfaceBoundary_bcs(lev, mfs, Stress_lev,
                                 x_theta_flux, y_theta_flux, z_theta_flux,
                                 x_vapor_flux, y_vapor_flux, z_vapor_flux,
                                 z_phys_mf, flux_evaluator, mf_face_flux_out);
    } else if (flux_method == FluxMethod::ROTATED_FLUX) {
        rotated_frame_flux flux_evaluator;
        compute_SurfaceBoundary_bcs(lev, mfs, Stress_lev,
                                 x_theta_flux, y_theta_flux, z_theta_flux,
                                 x_vapor_flux, y_vapor_flux, z_vapor_flux,
                                 z_phys_mf, flux_evaluator, mf_face_flux_out);
    } else if (flux_method == FluxMethod::SEA_FLUX) {
        prescribed_flux flux_evaluator(ref_theta_rough, ref_qsat_rough);
        compute_SurfaceBoundary_bcs(lev, mfs, Stress_lev,
                                 x_theta_flux, y_theta_flux, z_theta_flux,
                                 x_vapor_flux, y_vapor_flux, z_vapor_flux,
                                 z_phys_mf, flux_evaluator, mf_face_flux_out);
    } else if (flux_method == FluxMethod::BULK_TRANSFER) {
        exchange_coeff_flux flux_evaluator(m_drag_coeff, m_heat_coeff, m_vapor_transfer_coef, m_bulk_use_fixed_theta_flux, m_bulk_fixed_theta_flux);
        compute_SurfaceBoundary_bcs(lev, mfs, Stress_lev,
                                 x_theta_flux, y_theta_flux, z_theta_flux,
                                 x_vapor_flux, y_vapor_flux, z_vapor_flux,
                                 z_phys_mf, flux_evaluator, mf_face_flux_out);
    } else if (flux_method == FluxMethod::USER_SPEC) {
        user_defined_flux flux_evaluator(surf_rho_given);
        compute_SurfaceBoundary_bcs(lev, mfs, Stress_lev,
                                 x_theta_flux, y_theta_flux, z_theta_flux,
                                 x_vapor_flux, y_vapor_flux, z_vapor_flux,
                                 z_phys_mf, flux_evaluator, mf_face_flux_out);
    } else {
        amrex::Abort("Unknown surface layer flux calculation type");
    }
}

void
SurfaceBoundary::impose_SurfaceBoundary_bcs_EB (const int& lev,
                                       Vector<const MultiFab*> mfs,
                                       Vector<Vector<std::unique_ptr<MultiFab>>>& embedded_stress,
                                       MultiFab* x_theta_flux,
                                       MultiFab* y_theta_flux,
                                       MultiFab* Heatflux3_EB,
                                       MultiFab* x_vapor_flux,
                                       MultiFab* y_vapor_flux,
                                       MultiFab* z_vapor_flux)
{
    if (flux_method == FluxMethod::MOST_FLUX) {
        stability_flux_model flux_evaluator;
        compute_SurfaceBoundary_bcs_EB(lev, mfs, embedded_stress,
                                 x_theta_flux, y_theta_flux, Heatflux3_EB,
                                 x_vapor_flux, y_vapor_flux, z_vapor_flux,
                                 flux_evaluator);
    } else {
        amrex::Abort("Not implemented surface layer flux calculation type for EB");
    }
}

template <typename FluxEvaluator>
void
SurfaceBoundary::compute_SurfaceBoundary_bcs (const int& lev,
                                        Vector<const MultiFab*> mfs,
                                        Vector<std::unique_ptr<MultiFab>>& Stress_lev,
                                        MultiFab* x_theta_flux,
                                        MultiFab* y_theta_flux,
                                        MultiFab* z_theta_flux,
                                        MultiFab* x_vapor_flux,
                                        MultiFab* y_vapor_flux,
                                        MultiFab* z_vapor_flux,
                                        const MultiFab* z_phys_mf,
                                        const FluxEvaluator& flux_evaluator,
                                        MultiFab* mf_face_flux_out)
{
    bool rotate = m_use_frame;

    const int dir = m_face.coordDir();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !mfs.empty() && mfs[0] != nullptr,
        "Surface-layer stress computation requires a conserved-state MultiFab.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        Stress_lev[StressIndex::stress13_mf] != nullptr && Stress_lev[StressIndex::stress23_mf] != nullptr,
        "stress13_mf and stress23_mf are required by surface-layer stress computation.");
    int sm_index = 0;
    if (m_face.isLow()) {
        sm_index = m_geom[lev].Domain().smallEnd(dir);
    } else {
        sm_index = m_geom[lev].Domain().bigEnd(dir);
    }

    if (dir == 0) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            Stress_lev[StressIndex::stress_zx] != nullptr,
            "stress_zx is required when imposing an x-face surface layer.");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            Stress_lev[StressIndex::stress_yx] != nullptr,
            "stress_yx is required when imposing an x-face surface layer.");
    } else if (dir == 1) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            Stress_lev[StressIndex::stress_zy] != nullptr,
            "stress_zy is required when imposing a y-face surface layer.");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            Stress_lev[StressIndex::shear_stress_12] != nullptr,
            "shear_stress_12 is required when imposing a y-face surface layer.");
    }

    const int klo = sm_index;
    const auto& dxInv = m_geom[lev].InvCellSizeArray();
    const Box domain = m_geom[lev].Domain();
    const int lo_node_i = domain.smallEnd(0);
    const int hi_node_i = domain.bigEnd(0) + 1;
    const int lo_node_j = domain.smallEnd(1);
    const int hi_node_j = domain.bigEnd(1) + 1;
    const int lo_node_k = domain.smallEnd(2);
    const int hi_node_k = domain.bigEnd(2) + 1;
    const bool lo_surf_i = m_surface_boundary_faces[Orientation::xlo()];
    const bool hi_surf_i = m_surface_boundary_faces[Orientation::xhi()];
    const bool lo_surf_j = m_surface_boundary_faces[Orientation::ylo()];
    const bool hi_surf_j = m_surface_boundary_faces[Orientation::yhi()];
    const bool lo_surf_k = m_surface_boundary_faces[Orientation::zlo()];
    const bool hi_surf_k = m_surface_boundary_faces[Orientation::zhi()];

    Box land_flux_columns = domain;
    for (int d = 0; d < 2; ++d) {
        if (m_geom[lev].isPeriodic(d) || d == dir) { land_flux_columns.grow(d, 1); }
    }
    const ColumnClamp domain_clamp(land_flux_columns);

    const bool has_land_flux_source = m_has_land_model_fluxes || (use_ext_model && ext_model_fluxes);
    const iMultiFab* held_column_flags =
        (has_land_flux_source && lev < m_land_model_held_profiles.size() && !m_land_model_held_profiles[lev].empty())
        ? &m_land_model_held_profiles[lev] : nullptr;

    const bool drift_on = m_use_surface_drift && dir == 2 && m_face.isLow();
    const MultiFab* surface_current_xcomp = drift_on ? get_surface_drift(lev, 0) : nullptr;
    const MultiFab* surface_current_ycomp = drift_on ? get_surface_drift(lev, 1) : nullptr;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!drift_on || (surface_current_xcomp && surface_current_ycomp),
        "The surface current has not been defined on this level.");

    for (MFIter mfi(*mfs[0]); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.tilebox();
        const Box owned_box = mfi.validbox();
        if (m_face.isLow()) {
            if (owned_box.smallEnd(dir) != klo ||
                bx.smallEnd(dir) != klo) {
                continue;
            }
            bx.setBig(dir, bx.smallEnd(dir));
        } else {
            if (owned_box.bigEnd(dir) != klo ||
                bx.bigEnd(dir) != klo) {
                continue;
            }
            bx.setSmall(dir, bx.bigEnd(dir));
        }

        const auto cell_state_arr = mfs[Vars::cons]->array(mfi);
        auto       wind_x_arr = mfs[Vars::xvel]->const_array(mfi);
        auto       wind_y_arr = mfs[Vars::yvel]->const_array(mfi);
        const auto wind_z_arr = mfs[Vars::zvel]->array(mfi);
        FArrayBox rel_u, rel_v;
        if (drift_on) {
            for (int comp_dir = 0; comp_dir < 2; ++comp_dir) {
                const MultiFab& vel = *mfs[(comp_dir == 0) ? Vars::xvel : Vars::yvel];
                FArrayBox&      rel = (comp_dir == 0) ? rel_u : rel_v;
                const Box plane = makeSlab(vel.fabbox(mfi.index()), 2, klo);
                rel.resize(plane, 1, The_Async_Arena());
                const auto v = vel.const_array(mfi);
                const auto c = ((comp_dir == 0) ? surface_current_xcomp : surface_current_ycomp)->const_array(mfi);
                const auto r = rel.array();
                ParallelFor(plane, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    r(i,j,k) = v(i,j,k) - c(i,j,k);
                });
            }
            wind_x_arr = rel_u.const_array();
            wind_y_arr = rel_v.const_array();
        }



        auto stress13_view =  Stress_lev[StressIndex::stress13_mf]->array(mfi);
        auto stress31_view = Stress_lev[StressIndex::stress_zx]
                     ? Stress_lev[StressIndex::stress_zx]->array(mfi) : Array4<Real>{};

        auto stress23_view =  Stress_lev[StressIndex::stress23_mf]->array(mfi);
        auto stress32_view = Stress_lev[StressIndex::stress_zy]
                     ? Stress_lev[StressIndex::stress_zy]->array(mfi) : Array4<Real>{};


        auto heatflux3_arr = z_theta_flux->array(mfi);
        auto moistflux3_arr = (z_vapor_flux)  ? z_vapor_flux->array(mfi)   : Array4<Real>{};

        auto obukhov_mo_len_arr   = mo_len[lev]->array(mfi);

        auto stress11_view = (m_use_frame) ? Stress_lev[StressIndex::stress_xx]->array(mfi) : Array4<Real>{};
        auto stress22_view = (m_use_frame) ? Stress_lev[StressIndex::stress_yy]->array(mfi) : Array4<Real>{};
        auto stress33_view = (m_use_frame) ? Stress_lev[StressIndex::stress_zz]->array(mfi) : Array4<Real>{};
        auto stress12_view = Stress_lev[StressIndex::shear_stress_12]
                     ? Stress_lev[StressIndex::shear_stress_12]->array(mfi) : Array4<Real>{};
        auto stress21_view = Stress_lev[StressIndex::stress_yx]
                     ? Stress_lev[StressIndex::stress_yx]->array(mfi) : Array4<Real>{};

        auto heatflux1_arr = (m_use_frame || dir == 0) ? x_theta_flux->array(mfi) : Array4<Real>{};
        auto heatflux2_arr = (m_use_frame || dir == 1) ? y_theta_flux->array(mfi) : Array4<Real>{};
        auto moistflux1_arr = (x_vapor_flux && (m_use_frame || dir == 0)) ? x_vapor_flux->array(mfi) : Array4<Real>{};
        auto moistflux2_arr = (y_vapor_flux && (m_use_frame || dir == 1)) ? y_vapor_flux->array(mfi) : Array4<Real>{};

        const auto phys_height_arr = (z_phys_mf) ? z_phys_mf->const_array(mfi) : Array4<const Real>{};

        const auto *const u_mean      = m_averager.get_layer_mean(lev,0);
        const auto *const v_mean_fab      = m_averager.get_layer_mean(lev,1);
        const auto *const w_avg      = m_averager.get_layer_mean(lev,2);
        const auto *const t_bar_val      = m_averager.get_layer_mean(lev,3);
        const auto *const mixr_avg      = m_averager.get_layer_mean(lev,4);
        const auto *const speed_avg_mf  = m_averager.get_layer_mean(lev,6);
        const auto *const xw_mag_avg = m_averager.get_layer_mean(lev,7);
        const auto *const yw_mag_avg = m_averager.get_layer_mean(lev,8);
        const auto *const ref_height_ptr   = m_averager.get_ref_height(lev);

        const auto u_mean_arr  = u_mean->array(mfi);
        const auto v_mean_arr  = v_mean_fab->array(mfi);
        const auto w_mean_arr  = w_avg->array(mfi);
        const auto temp_mean_arr  = t_bar_val->array(mfi);
        const auto mixr_avg_arr  = mixr_avg->array(mfi);
        const auto speed_mean_arr = speed_avg_mf->array(mfi);
        const auto yw_avg_arr = (dir == 0) ? yw_mag_avg->array(mfi) : Array4<Real>{};
        const auto xw_avg_arr = (dir == 1) ? xw_mag_avg->array(mfi) : Array4<Real>{};

        const auto dir_speed_avg_arr = ((dir == 0) ? yw_avg_arr : ((dir == 1) ? xw_avg_arr : speed_mean_arr));

        const auto ref_dist_arr = ref_height_ptr->array(mfi);
        const auto rough_arr   = z_0[lev].array(mfi);

        const auto sfc_ustar_view = u_scale[lev]->array(mfi);
        const auto temp_star_arr = tstar_mf[lev]->array(mfi);
        const auto moist_star_arr = moisture_scale[lev]->array(mfi);
        const auto temp_surf_arr = temp_surf[lev]->array(mfi);
        const auto vapor_surf_arr = surface_moisture[lev]->array(mfi);
        auto surf_src_arr = near_surf_source[lev]->array(mfi);

        auto land_cell_mask_arr      = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                      Array4<int> {};
        auto soil_heat_flux_arr = Array4<Real> {};
        for (int n(0); n<m_land_model_flux_lev[lev].size(); ++n) {
            if (m_land_model_flux_lev[lev][n] && toLower(m_land_model_flux_name[n]) == "soil_t_flux") {
                soil_heat_flux_arr = m_land_model_flux_lev[lev][n]->array(mfi);
            }
        }

        const SurfaceFluxBundle land_flux = get_land_model_flux_view(lev, mfi);
        const auto heat_flux_arr = land_flux.t_flux_slot;
        const auto vapor_sfc_flux_arr = land_flux.vapor_sfc_flux;
        const auto surf_tau13_arr = land_flux.stress13_mf;
        const auto surf_tau23_arr = land_flux.stress23_mf;
        const bool has_land_heat_flux = static_cast<bool>(heat_flux_arr);
        const FluxColumnMap flux_index_map{domain_clamp, ColumnClamp(owned_box),
                                     held_column_flags ? held_column_flags->const_array(mfi)
                                                  : Array4<const int>{}};
        {
            Box flux_column_box = amrex::grow(owned_box, IntVect(AMREX_D_DECL(1, 1, 0)));
            flux_column_box &= land_flux_columns;
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                spans_columns(heat_flux_arr, flux_column_box) &&
                spans_columns(vapor_sfc_flux_arr, flux_column_box) &&
                spans_columns(surf_tau13_arr, flux_column_box) &&
                spans_columns(surf_tau23_arr, flux_column_box),
                "SurfaceBoundary: the LSM fluxes must carry one filled lateral ghost cell "
                "for the surface stresses");
        }
        const bool uses_custom_flux = (flux_method == FluxMethod::USER_SPEC);
        const bool uses_rico_flux   = (flux_method == FluxMethod::SEA_FLUX);


        const bool on_lower_side = m_face.isLow();

        amrex::Array4<amrex::Real> surf_flux_arr;
        if (mf_face_flux_out != nullptr) {
            surf_flux_arr = mf_face_flux_out->array(mfi);
        }

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real temp_flux;
            int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,0) : 1;
            const bool land_flux_usable = land_flux.valid(i,j);
            const bool land_flux_ok = (on_land == 1 && land_flux_usable);
            if (land_flux_ok) {
                temp_flux = cell_state_arr(i,j,k,ConsDensity_comp) * heat_flux_arr(i,j,0);
                if(surf_flux_arr) {
                    surf_flux_arr(i,j,0,0) = temp_flux;
                }
            } else if (on_land == 2) {
                temp_flux = zero;
                if(surf_flux_arr) {
                    surf_flux_arr(i,j,0,0) = temp_flux;
                }
            } else {
                temp_flux = flux_evaluator.compute_temp_flux(i, j, k, dir,
                                                 cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                 dir_speed_avg_arr, temp_mean_arr, sfc_ustar_view,
                                                 temp_star_arr, temp_surf_arr);
                if (surf_flux_arr) {
                    surf_flux_arr(i,j,0,0) = temp_flux;
                }
            }

            if (soil_heat_flux_arr && on_land == 1) {
                soil_heat_flux_arr(i,j,k) = temp_flux / cell_state_arr(i,j,k,ConsDensity_comp);
            }

            surf_src_arr(i,j,k) = surface_origin::origin_to_real(
                surface_origin::tag_scalar_origin(
                    uses_custom_flux, uses_rico_flux, on_land, has_land_heat_flux, land_flux_usable));

            if (rotate) {
                turn_scalar_flux(i, j, k, dir, temp_flux, dxInv, phys_height_arr,
                                   heatflux1_arr, heatflux2_arr, heatflux3_arr);
            } else {
                if (!on_lower_side && dir != 2) {
                    temp_flux = -temp_flux;
                }

                if (dir == 0) {
                    if (!on_lower_side) {
                        heatflux1_arr(i+1,j,k) = temp_flux;
                    } else {
                        heatflux1_arr(i,j,k) = temp_flux;
                    }
                } else if (dir == 1) {
                    if (!on_lower_side) {
                        heatflux2_arr(i,j+1,k) = temp_flux;
                    } else {
                        heatflux2_arr(i,j,k) = temp_flux;
                    }
                } else {
                    if (!on_lower_side) {
                        heatflux3_arr(i,j,k+1) = temp_flux;
                    } else {
                        heatflux3_arr(i,j,k) = temp_flux;
                    }
                }
            }
        });

        if (moisture_active) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real MoistFlux;
                int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,0) : 1;
                const bool land_flux_usable = land_flux.valid(i,j);
                const bool land_flux_ok = (on_land == 1 && land_flux_usable);
                if (land_flux_ok) {
                    MoistFlux = cell_state_arr(i,j,k,ConsDensity_comp) * vapor_sfc_flux_arr(i,j,0);
                    if(surf_flux_arr) {
                        surf_flux_arr(i,j,0,1) = MoistFlux;
                    }
                } else if (on_land == 2) {
                    MoistFlux = zero;
                    if(surf_flux_arr) {
                        surf_flux_arr(i,j,0,1) = MoistFlux;
                    }
                } else {
                    MoistFlux = flux_evaluator.compute_vapor_flux(i, j, k, dir,
                                                     cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                     dir_speed_avg_arr, mixr_avg_arr, sfc_ustar_view,
                                                     moist_star_arr, vapor_surf_arr);
                    if (surf_flux_arr) {
                        surf_flux_arr(i,j,0,1) = MoistFlux;
                    }
                }

                if (rotate) {
                    turn_scalar_flux(i, j, k, dir, MoistFlux, dxInv, phys_height_arr,
                                       moistflux1_arr, moistflux2_arr, moistflux3_arr);
                } else {
                    if (!on_lower_side && dir != 2) {
                        MoistFlux = -MoistFlux;
                    }

                    if (dir == 0) {
                        if (!on_lower_side) {
                            moistflux1_arr(i+1,j,k) = MoistFlux;
                        } else {
                            moistflux1_arr(i,j,k) = MoistFlux;
                        }
                    } else if (dir == 1) {
                        if (!on_lower_side) {
                            moistflux2_arr(i,j+1,k) = MoistFlux;
                        } else {
                            moistflux2_arr(i,j,k) = MoistFlux;
                        }
                    } else {
                        if (!on_lower_side) {
                            moistflux3_arr(i,j,k+1) = MoistFlux;
                        } else {
                            moistflux3_arr(i,j,k) = MoistFlux;
                        }
                    }
                }
            });
        }

        if (!rotate) {
            const IntVect shear_x_nodal = (dir == 2) ? IntVect(1,0,1) : IntVect(1,1,0);
            Box bxx = convert(bx, shear_x_nodal);
            const int shear_x_face_index = on_lower_side
                                         ? m_geom[lev].Domain().smallEnd(dir)
                                         : m_geom[lev].Domain().bigEnd(dir) + 1;
            bxx.setRange(dir, shear_x_face_index);
            ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real stress_comp_x;
                int surf_class_hi = (land_cell_mask_arr) ? land_cell_mask_arr(i  ,j,0) : 1;
                int surf_class_lo = (land_cell_mask_arr) ? land_cell_mask_arr(i-1,j,0) : 1;
                const int ihi = flux_index_map.i(i  ,j), jhi = flux_index_map.j(i  ,j);
                const int ilo = flux_index_map.i(i-1,j), jlo = flux_index_map.j(i-1,j);
                const bool land_flux_ok_hi = (surf_class_hi == 1 && land_flux.valid(ihi,jhi));
                const bool land_flux_ok_lo = (surf_class_lo == 1 && land_flux.valid(ilo,jlo));
                if (land_flux_ok_hi || land_flux_ok_lo) {
                    const Real dens_hi = cell_state_arr(i  ,j,k,ConsDensity_comp);
                    const Real dens_lo = cell_state_arr(i-1,j,k,ConsDensity_comp);
                    const Real similarity_stress = (!land_flux_ok_hi || !land_flux_ok_lo) ?
                        flux_evaluator.compute_x_stress(i, j, k, dir,
                                                 cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                 dir_speed_avg_arr, u_mean_arr, v_mean_arr, w_mean_arr, sfc_ustar_view) : zero;
                    const auto result = surface_stress_utils::blend_stress_sources(
                        dens_lo, dens_hi, surf_tau13_arr(ilo,jlo,0), surf_tau13_arr(ihi,jhi,0),
                        land_flux_ok_lo, land_flux_ok_hi, similarity_stress);
                    stress_comp_x = result.blended_stress;
                } else if (surf_class_hi == 2 || surf_class_lo == 2) {
                    stress_comp_x = zero;
                } else {
                    stress_comp_x = flux_evaluator.compute_x_stress(i, j, k, dir,
                                                       cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                       dir_speed_avg_arr, u_mean_arr, v_mean_arr, w_mean_arr, sfc_ustar_view);
                }

                if (dir == 0) {
                    store_mirrored_stress(stress21_view, stress12_view, i, j, k, stress_comp_x,
                                          j, lo_surf_j, lo_node_j, hi_surf_j, hi_node_j);
                } else if (dir == 1) {
                    store_mirrored_stress(stress12_view, stress21_view, i, j, k, stress_comp_x,
                                          i, lo_surf_i, lo_node_i, hi_surf_i, hi_node_i);
                } else {
                    store_mirrored_stress(stress13_view, stress31_view, i, j, k, stress_comp_x,
                                          i, lo_surf_i, lo_node_i, hi_surf_i, hi_node_i);
                }
            });

            const IntVect shear_y_nodal = (dir == 0) ? IntVect(1,0,1) : IntVect(0,1,1);
            Box bxy = convert(bx, shear_y_nodal);
            const int shear_y_face_index = on_lower_side
                                         ? m_geom[lev].Domain().smallEnd(dir)
                                         : m_geom[lev].Domain().bigEnd(dir) + 1;
            bxy.setRange(dir, shear_y_face_index);
            ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real stress_comp_y;
                int surf_class_hi = (land_cell_mask_arr) ? land_cell_mask_arr(i,j  ,0) : 1;
                int surf_class_lo = (land_cell_mask_arr) ? land_cell_mask_arr(i,j-1,0) : 1;
                const int ihi = flux_index_map.i(i,j  ), jhi = flux_index_map.j(i,j  );
                const int ilo = flux_index_map.i(i,j-1), jlo = flux_index_map.j(i,j-1);
                const bool land_flux_ok_hi = (surf_class_hi == 1 && land_flux.valid(ihi,jhi));
                const bool land_flux_ok_lo = (surf_class_lo == 1 && land_flux.valid(ilo,jlo));
                if (land_flux_ok_hi || land_flux_ok_lo) {
                    const Real dens_hi = cell_state_arr(i,j  ,k,ConsDensity_comp);
                    const Real dens_lo = cell_state_arr(i,j-1,k,ConsDensity_comp);
                    const Real similarity_stress = (!land_flux_ok_hi || !land_flux_ok_lo) ?
                        flux_evaluator.compute_y_stress(i, j, k, dir,
                                                 cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                 dir_speed_avg_arr, u_mean_arr, v_mean_arr, w_mean_arr, sfc_ustar_view) : zero;
                    const auto result = surface_stress_utils::blend_stress_sources(
                        dens_lo, dens_hi, surf_tau23_arr(ilo,jlo,0), surf_tau23_arr(ihi,jhi,0),
                        land_flux_ok_lo, land_flux_ok_hi, similarity_stress);
                    stress_comp_y = result.blended_stress;
                } else if (surf_class_hi == 2 || surf_class_lo == 2) {
                    stress_comp_y = zero;
                } else {
                    stress_comp_y = flux_evaluator.compute_y_stress(i, j, k, dir,
                                                       cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                       dir_speed_avg_arr, u_mean_arr, v_mean_arr, w_mean_arr, sfc_ustar_view);
                }

                if (dir == 0) {
                    store_mirrored_stress(stress31_view, stress13_view, i, j, k, stress_comp_y,
                                          k, lo_surf_k, lo_node_k, hi_surf_k, hi_node_k);
                } else if (dir == 1) {
                    store_mirrored_stress(stress32_view, stress23_view, i, j, k, stress_comp_y,
                                          k, lo_surf_k, lo_node_k, hi_surf_k, hi_node_k);
                } else {
                    store_mirrored_stress(stress23_view, stress32_view, i, j, k, stress_comp_y,
                                          j, lo_surf_j, lo_node_j, hi_surf_j, hi_node_j);
                }
            });
        } else {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dir == 2 && m_face.isLow(), "Stress rotation only supported for zlo face");
            Box nodal_xy_box = convert(bx, IntVect(1,1,0));
            ParallelFor(nodal_xy_box, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                Real face_stress_val = flux_evaluator.compute_x_stress(i, j, k, dir,
                                                        cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                        dir_speed_avg_arr, u_mean_arr, v_mean_arr, w_mean_arr, sfc_ustar_view);
                turn_stress_tensor(i, j, k, dir, face_stress_val, dxInv, phys_height_arr,
                                     wind_x_arr, wind_y_arr, wind_z_arr,
                                     stress11_view, stress22_view, stress33_view,
                                     stress12_view, stress21_view,
                                     stress13_view, stress31_view,
                                     stress23_view, stress32_view);
                });
        }


        if (flux_method == FluxMethod::BULK_TRANSFER) {
            constexpr Real eps  = std::numeric_limits<Real>::epsilon();
            bool l_vapor_active = moisture_active;
            const Real fric_vel_min = m_bulk_use_fixed_theta_flux ? Real(0.001) : eps;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int  )
            {
                Real rho = cell_state_arr(i,j,klo,ConsDensity_comp);
                Real Thd = cell_state_arr(i,j,klo,RhoPotTemp_comp) / rho;
                Real qv  = (l_vapor_active) ? cell_state_arr(i,j,klo,RhoMoist1_comp) / rho : zero;
                Real Thv = Thd * (one + virtual_temp_coef*qv);

                Real tau = std::sqrt( stress13_view(i,j,klo)/rho * stress13_view(i,j,klo)/rho
                                    + stress23_view(i,j,klo)/rho * stress23_view(i,j,klo)/rho );
                sfc_ustar_view(i,j,0) = amrex::max(std::sqrt(tau),eps);
                const Real fric_vel_d = amrex::max(sfc_ustar_view(i,j,0), fric_vel_min);

                if (heatflux3_arr(i,j,klo)>=zero) {
                    temp_star_arr(i,j,0) = amrex::min(-heatflux3_arr(i,j,klo) / (rho * fric_vel_d),-eps);
                } else {
                    temp_star_arr(i,j,0) = amrex::max(-heatflux3_arr(i,j,klo) / (rho * fric_vel_d),eps);
                }
                if (!l_vapor_active) {
                    moist_star_arr(i,j,0) = zero;
                } else if (moistflux3_arr(i,j,klo)>=zero) {
                    moist_star_arr(i,j,0) = amrex::min(-moistflux3_arr(i,j,klo) / (rho * fric_vel_d),-eps);
                } else {
                    moist_star_arr(i,j,0) = amrex::max(-moistflux3_arr(i,j,klo) / ( rho * fric_vel_d),eps);
                }
                Real virt_tstar = temp_star_arr(i,j,0)*(one + virtual_temp_coef*qv) + virtual_temp_coef*Thd*moist_star_arr(i,j,0);
                virt_tstar = (virt_tstar >= zero) ? amrex::max(virt_tstar, eps) : amrex::min(virt_tstar, -eps);
                obukhov_mo_len_arr(i,j,0) = ( fric_vel_d * fric_vel_d * Thv ) /
                                  ( VON_KARMAN * GRAVITY_ACCEL * virt_tstar );
                rough_arr(i,j,0)  = Estimate_roughness_length(ref_dist_arr(i,j,0),   obukhov_mo_len_arr(i,j,0),
                                                    speed_mean_arr(i,j,0), sfc_ustar_view(i,j,0));
            });
        }

    }

    fill_plane_edges(lev, *near_surf_source[lev]);
}

template <typename FluxEvaluator>
void
SurfaceBoundary::compute_SurfaceBoundary_bcs_EB (const int& lev,
                                        Vector<const MultiFab*> mfs,
                                        Vector<Vector<std::unique_ptr<MultiFab>>>& embedded_stress,
                                        [[maybe_unused]] MultiFab* x_theta_flux,
                                        [[maybe_unused]] MultiFab* y_theta_flux,
                                        MultiFab* Heatflux3_EB,
                                        [[maybe_unused]] MultiFab* x_vapor_flux,
                                        [[maybe_unused]] MultiFab* y_vapor_flux,
                                        [[maybe_unused]] MultiFab* z_vapor_flux,
                                        const FluxEvaluator& flux_evaluator)
{
    const int dir = m_face.coordDir();
    const auto& cc_factory = m_eb_objects[lev]->get_readonly_eb_factory();
    const auto& cc_cell_flags = cc_factory->getMultiEBCellFlagFab();
    const auto& cell_fluid_frac = cc_factory->getVolFrac();

    const auto& xface_factory = m_eb_objects[lev]->get_xface_factory();
    const auto& u_face_flags = xface_factory->getMultiEBCellFlagFab();
    const auto& u_volume_fraction = xface_factory->getVolFrac();

    const auto& yface_factory = m_eb_objects[lev]->get_yface_factory();
    const auto& v_face_flags = yface_factory->getMultiEBCellFlagFab();
    const auto& v_volume_fraction = yface_factory->getVolFrac();

    const auto& zface_factory = m_eb_objects[lev]->fetch_w_face_factory();
    const auto& w_face_flags = zface_factory->getMultiEBCellFlagFab();
    const auto& w_volume_fraction = zface_factory->getVolFrac();

    near_surf_source[lev]->setVal(
        surface_origin::origin_to_real(surface_origin::SurfaceOrigin::Missing));

    for (MFIter mfi(*mfs[0]); mfi.isValid(); ++mfi)
    {
        const auto& cell_center_flags = cc_cell_flags[mfi];
        const auto& u_face_flag = u_face_flags[mfi];
        const auto& v_face_flag = v_face_flags[mfi];
        const auto& w_face_flag = w_face_flags[mfi];

        if (cell_center_flags.getType() != FabType::singlevalued &&
            u_face_flag.getType() != FabType::singlevalued &&
            v_face_flag.getType() != FabType::singlevalued &&
            w_face_flag.getType() != FabType::singlevalued
        ) continue;

        auto const cell_flag_arr = cell_center_flags.const_array();
        auto const u_face_flag_arr = u_face_flag.const_array();
        auto const v_face_flag_arr = v_face_flag.const_array();
        auto const w_face_flag_arr = w_face_flag.const_array();

        auto const cell_fluid_frac_arr = cell_fluid_frac.const_array(mfi);
        auto const u_fluid_frac_arr = u_volume_fraction.const_array(mfi);
        auto const v_fluid_frac_arr = v_volume_fraction.const_array(mfi);
        auto const w_fluid_frac_arr = w_volume_fraction.const_array(mfi);

        auto const face_normal_arr = (cell_center_flags.getType() == FabType::singlevalued) ?
            cc_factory->getBndryNormal().const_array(mfi) : Array4<const Real>{};
        auto const u_normal_arr = (u_face_flag.getType() == FabType::singlevalued) ?
            xface_factory->getBndryNormal().const_array(mfi) : Array4<const Real>{};
        auto const v_normal_arr = (v_face_flag.getType() == FabType::singlevalued) ?
            yface_factory->getBndryNormal().const_array(mfi) : Array4<const Real>{};
        auto const w_normal_arr = (w_face_flag.getType() == FabType::singlevalued) ?
            zface_factory->getBndryNormal().const_array(mfi) : Array4<const Real>{};

        const auto cell_state_arr  = mfs[Vars::cons]->array(mfi);
        const auto wind_x_arr  = mfs[Vars::xvel]->array(mfi);
        const auto wind_y_arr  = mfs[Vars::yvel]->array(mfi);
        const auto wind_z_arr  = mfs[Vars::zvel]->array(mfi);

        auto u_tau13_arr = embedded_stress[EBStressComponent::tau_cutcell13][EBFaceDirection::xface]->array(mfi);
        auto v_tau13_arr = embedded_stress[EBStressComponent::tau_cutcell13][EBFaceDirection::yface]->array(mfi);
        auto w_tau13_arr = embedded_stress[EBStressComponent::tau_cutcell13][EBFaceDirection::z_face_mf]->array(mfi);

        auto u_tau23_arr = embedded_stress[EBStressComponent::tau_cutcell23][EBFaceDirection::xface]->array(mfi);
        auto v_tau23_arr = embedded_stress[EBStressComponent::tau_cutcell23][EBFaceDirection::yface]->array(mfi);
        auto w_tau23_arr = embedded_stress[EBStressComponent::tau_cutcell23][EBFaceDirection::z_face_mf]->array(mfi);

        auto heatflux3_arr = Heatflux3_EB->array(mfi);

        const auto *const u_mean     = m_averager.get_layer_mean(lev,0);
        const auto *const v_mean_fab     = m_averager.get_layer_mean(lev,1);

        const auto *const t_bar_val     = m_averager.get_layer_mean(lev,3);
        const auto *const speed_avg_mf = m_averager.get_layer_mean(lev,6);
        const auto *const xw_mag_avg = m_averager.get_layer_mean(lev,7);
        const auto *const yw_mag_avg = m_averager.get_layer_mean(lev,8);

        const auto u_mean_arr  = u_mean->array(mfi);
        const auto v_mean_arr  = v_mean_fab->array(mfi);
        const auto temp_mean_arr  = t_bar_val->array(mfi);
        const auto speed_mean_arr = speed_avg_mf->array(mfi);
        const auto yw_avg_arr = (dir == 0) ? yw_mag_avg->array(mfi) : Array4<Real>{};
        const auto xw_avg_arr = (dir == 1) ? xw_mag_avg->array(mfi) : Array4<Real>{};

        const auto dir_speed_avg_arr = ((dir == 0) ? yw_avg_arr : ((dir == 1) ? xw_avg_arr : speed_mean_arr));

        const auto sfc_ustar_view = u_scale[lev]->array(mfi);
        const auto temp_star_arr = tstar_mf[lev]->array(mfi);
        const auto temp_surf_arr = temp_surf[lev]->array(mfi);

        Box bx = mfi.tilebox();
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (cell_flag_arr(i,j,k).isSingleValued()) {
                Real temp_flux = flux_evaluator.compute_temp_flux(i, j, k,
                                                    cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                    dir_speed_avg_arr, temp_mean_arr, sfc_ustar_view,
                                                    temp_star_arr, temp_surf_arr,
                                                    u_fluid_frac_arr, v_fluid_frac_arr, w_fluid_frac_arr,
                                                    face_normal_arr);
                heatflux3_arr(i,j,k) = temp_flux;
            }
        });

        Box bxx = surroundingNodes(bx,0);
        Box bxy = surroundingNodes(bx,1);
        Box bxz = surroundingNodes(bx,2);
        ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (u_face_flag_arr(i,j,k).isSingleValued()) {
                Real stress_comp_x = flux_evaluator.compute_x_stress(i, j, k,
                                                        cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                        dir_speed_avg_arr, u_mean_arr, sfc_ustar_view,
                                                        u_fluid_frac_arr, v_fluid_frac_arr, w_fluid_frac_arr,
                                                        cell_fluid_frac_arr, cell_flag_arr,
                                                        u_normal_arr, 0);
                u_tau13_arr(i,j,k) = stress_comp_x;
            }
        });
        ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (v_face_flag_arr(i,j,k).isSingleValued()) {
                Real stress_comp_x = flux_evaluator.compute_x_stress(i, j, k,
                                                        cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                        dir_speed_avg_arr, u_mean_arr, sfc_ustar_view,
                                                        u_fluid_frac_arr, v_fluid_frac_arr, w_fluid_frac_arr,
                                                        cell_fluid_frac_arr, cell_flag_arr,
                                                        v_normal_arr, 1);
                v_tau13_arr(i,j,k) = stress_comp_x;
            }
        });
        ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (w_face_flag_arr(i,j,k).isSingleValued()) {
                Real stress_comp_x = flux_evaluator.compute_x_stress(i, j, k,
                                                        cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                        dir_speed_avg_arr, u_mean_arr, sfc_ustar_view,
                                                        u_fluid_frac_arr, v_fluid_frac_arr, w_fluid_frac_arr,
                                                        cell_fluid_frac_arr, cell_flag_arr,
                                                        w_normal_arr, 2);
                w_tau13_arr(i,j,k) = stress_comp_x;
            }
        });

        ParallelFor(bxx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (u_face_flag_arr(i,j,k).isSingleValued()) {
                Real stress_comp_y = flux_evaluator.compute_y_stress(i, j, k,
                                                        cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                        dir_speed_avg_arr, v_mean_arr, sfc_ustar_view,
                                                        u_fluid_frac_arr, v_fluid_frac_arr, w_fluid_frac_arr,
                                                        cell_fluid_frac_arr, cell_flag_arr, u_normal_arr, 0);
                u_tau23_arr(i,j,k) = stress_comp_y;
            }
        });
        ParallelFor(bxy, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (v_face_flag_arr(i,j,k).isSingleValued()) {
                Real stress_comp_y = flux_evaluator.compute_y_stress(i, j, k,
                                                        cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                        dir_speed_avg_arr, v_mean_arr, sfc_ustar_view,
                                                        u_fluid_frac_arr, v_fluid_frac_arr, w_fluid_frac_arr,
                                                        cell_fluid_frac_arr, cell_flag_arr, v_normal_arr, 1);
                v_tau23_arr(i,j,k) = stress_comp_y;
            }
        });
        ParallelFor(bxz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (w_face_flag_arr(i,j,k).isSingleValued()) {
                Real stress_comp_y = flux_evaluator.compute_y_stress(i, j, k,
                                                        cell_state_arr, wind_x_arr, wind_y_arr, wind_z_arr,
                                                        dir_speed_avg_arr, v_mean_arr, sfc_ustar_view,
                                                        u_fluid_frac_arr, v_fluid_frac_arr, w_fluid_frac_arr,
                                                        cell_fluid_frac_arr, cell_flag_arr, w_normal_arr, 2);
                w_tau23_arr(i,j,k) = stress_comp_y;
            }
        });
    }

}

SurfaceFluxBundle
SurfaceBoundary::get_land_model_flux_view (const int& lev,
                                 const MFIter& mfi) const
{
    if (use_ext_model && ext_model_fluxes) {
        return m_ext_model->fetch_flux_bundle(lev, mfi);
    }
    SurfaceFluxBundle flux;
    for (int n(0); n<m_land_model_flux_lev[lev].size(); ++n) {
        if (!m_land_model_flux_lev[lev][n]) { continue; }
        if (toLower(m_land_model_flux_name[n]) == "t_flux_slot") { flux.t_flux_slot = m_land_model_flux_lev[lev][n]->const_array(mfi); }
        if (toLower(m_land_model_flux_name[n]) == "vapor_sfc_flux") { flux.vapor_sfc_flux = m_land_model_flux_lev[lev][n]->const_array(mfi); }
        if (toLower(m_land_model_flux_name[n]) == "stress13_mf")  { flux.stress13_mf  = m_land_model_flux_lev[lev][n]->const_array(mfi); }
        if (toLower(m_land_model_flux_name[n]) == "stress23_mf")  { flux.stress23_mf  = m_land_model_flux_lev[lev][n]->const_array(mfi); }
    }
    return flux;
}

void
SurfaceBoundary::set_forcing_params_from_file (const int& lev,
                                               const MultiFab& state_working,
                                               const Real& theta_flux_in,
                                               const Real& q_flux_in,
                                               const Real& forcing_stress)
{
    u_scale[lev]->setVal(std::sqrt(forcing_stress));

    const int klo = m_geom[lev].Domain().smallEnd(2);
    const Real dens_heat_flux = theta_flux_in / dry_spheat;
    const Real dens_moist_flux = q_flux_in / L_v;

    for (MFIter mfi(*tstar_mf[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();

        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }
        gtbx &= state_working.fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        const auto cell_state_arr   = state_working.const_array(mfi);
        const auto temp_star_arr = tstar_mf[lev]->array(mfi);
        const auto moist_star_arr = moisture_scale[lev]->array(mfi);

        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const Real rho = cell_state_arr(i,j,klo,ConsDensity_comp);
            temp_star_arr(i,j,k) = dens_heat_flux / rho;
            moist_star_arr(i,j,k) = dens_moist_flux / rho;
        });
    }
}

void
SurfaceBoundary::derive_face_params_from_land_model_fluxes (const int& lev,
                                                  MultiFab& state_working)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<int>(m_face) == Orientation::zlo(),
        "LSM surface-layer parameters are supported only on the z-low face.");

    Real eps = std::numeric_limits<amrex::Real>::epsilon();
    bool vapor_on = moisture_active;
    const int klo = m_geom[lev].Domain().smallEnd(2);
    const auto *const speed_avg_ptr  = m_averager.get_layer_mean(lev,6);
    const auto *const ref_height_ptr = m_averager.get_ref_height(lev);
    for (MFIter mfi(state_working); mfi.isValid(); ++mfi) {

        Box vbx = mfi.validbox();
        if (vbx.smallEnd(2) != klo) { continue; }
        vbx.makeSlab(2,0);

        const ColumnClamp col(vbx);
        const int idx = mfi.index();
        Box gbx = amrex::grow(vbx, IntVect(AMREX_D_DECL(u_scale[lev]->nGrow(0),
                                                        u_scale[lev]->nGrow(1), 0)));
        Box state_slab = state_working.fabbox(idx);
        state_slab.setRange(2, 0);
        gbx &= u_scale[lev]->fabbox(idx);
        gbx &= z_0[lev].fabbox(idx);
        gbx &= speed_avg_ptr->fabbox(idx);
        gbx &= ref_height_ptr->fabbox(idx);
        gbx &= state_slab;
        if (m_land_mask_lev[lev][0]) { gbx &= m_land_mask_lev[lev][0]->fabbox(idx); }

        const Array4<const Real> cell_state_arr = state_working.const_array(mfi);

        const auto sfc_ustar_view = u_scale[lev]->array(mfi);
        const auto temp_star_arr = tstar_mf[lev]->array(mfi);
        const auto moist_star_arr = moisture_scale[lev]->array(mfi);
        const auto obukhov_mo_len_arr   = mo_len[lev]->array(mfi);

        const auto speed_mean_arr  = speed_avg_ptr->array(mfi);
        const auto ref_dist_arr = ref_height_ptr->array(mfi);
        const auto rough_arr   = z_0[lev].array(mfi);

        const auto conv_vel_arr = (m_include_w_scale) ? w_scale[lev]->array(mfi) : Array4<Real> {};
        const auto pbl_height_arr   = (m_include_w_scale) ? bl_height[lev]->const_array(mfi) : Array4<const Real> {};

        auto land_cell_mask_arr      = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                      Array4<int> {};
        const SurfaceFluxBundle land_flux = get_land_model_flux_view(lev, mfi);
        const auto land_heat_flux_arr = land_flux.t_flux_slot;
        const auto land_moist_flux_arr = land_flux.vapor_sfc_flux;
        const auto land_tau13_arr  = land_flux.stress13_mf;
        const auto land_tau23_arr  = land_flux.stress23_mf;

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int  ) noexcept
        {
            int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,0) : 1;
            const int li = col.i(i);
            const int lj = col.j(j);
            if (on_land == 1 && land_flux.valid(li,lj)) {
                const Real t_flux_slot = land_heat_flux_arr(li,lj,0);
                const Real vapor_sfc_flux = land_moist_flux_arr(li,lj,0);
                Real rho = cell_state_arr(i,j,klo,ConsDensity_comp);
                Real Thd = cell_state_arr(i,j,klo,RhoPotTemp_comp) / rho;
                Real qv  = (vapor_on) ? cell_state_arr(i,j,klo,RhoMoist1_comp) / rho : zero;
                Real Thv = Thd * (one + virtual_temp_coef*qv);
                Real tau = std::sqrt( land_tau13_arr(li,lj,0)*land_tau13_arr(li,lj,0)
                                    + land_tau23_arr(li,lj,0)*land_tau23_arr(li,lj,0) );
                sfc_ustar_view(i,j,0) = amrex::max(std::sqrt(tau),eps);
                if (t_flux_slot>=zero) {
                    temp_star_arr(i,j,0) = amrex::min(-t_flux_slot / sfc_ustar_view(i,j,0),-eps);
                } else {
                    temp_star_arr(i,j,0) = amrex::max(-t_flux_slot / sfc_ustar_view(i,j,0),eps);
                }
                if (vapor_sfc_flux>=zero) {
                    moist_star_arr(i,j,0) = amrex::min(-vapor_sfc_flux / sfc_ustar_view(i,j,0),-eps);
                } else {
                    moist_star_arr(i,j,0) = amrex::max(-vapor_sfc_flux / sfc_ustar_view(i,j,0),eps);
                }
                Real virt_tstar = temp_star_arr(i,j,0)*(one + virtual_temp_coef*qv) + virtual_temp_coef*Thd*moist_star_arr(i,j,0);
                virt_tstar = (virt_tstar >= zero) ? amrex::max(virt_tstar, eps) : amrex::min(virt_tstar, -eps);
                obukhov_mo_len_arr(i,j,0) = ( sfc_ustar_view(i,j,0) * sfc_ustar_view(i,j,0) * Thv ) /
                                  ( VON_KARMAN * GRAVITY_ACCEL * virt_tstar );
                rough_arr(i,j,0)   = Estimate_roughness_length(ref_dist_arr(i,j,0),   obukhov_mo_len_arr(i,j,0),
                                                    speed_mean_arr(i,j,0), sfc_ustar_view(i,j,0));
                if (conv_vel_arr) {
                    conv_vel_arr(i,j,0) = calc_conv_vel(sfc_ustar_view(i,j,0), temp_star_arr(i,j,0),
                                                   moist_star_arr(i,j,0), pbl_height_arr(i,j,0),
                                                   Thd, Thv, qv);
                }
            }
        });
    }
}

void
SurfaceBoundary::fill_tsurf_from_sea_and_skin (const int& lev,
                                           const double& elapsed_low_time,
                                           const MultiFab& state_working,
                                           const std::unique_ptr<MultiFab>& z_phys_nd,
                                           atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    int sst_time_count = static_cast<int>(m_sea_lev[lev].size());

    double dT = m_forcing_interval;

    int sst_idx_lo, sst_idx_hi;
    Real alpha;

    if (sst_time_count > 1) {
        sst_idx_lo = static_cast<int>( elapsed_low_time /  dT);
        alpha = static_cast<Real>((elapsed_low_time - sst_idx_lo * dT) / dT);

        AMREX_ALWAYS_ASSERT( alpha >= zero && alpha <= one);

        sst_idx_hi = sst_idx_lo + 1;

        if (elapsed_low_time >= m_forcing_end_time - m_forcing_start_time) {
            sst_idx_lo = static_cast<int>(m_sea_lev[lev].size())-1;
            sst_idx_hi = sst_idx_lo;
            alpha     = zero;
        }

        AMREX_ALWAYS_ASSERT( (sst_idx_lo >= 0) && (sst_idx_hi < m_sea_lev[lev].size()));
    } else {
        sst_idx_lo = 0;
        sst_idx_hi = 0;
        alpha     = one;
    }
    AMREX_ALWAYS_ASSERT( alpha >= zero && alpha <= one);

    Real oma   = one - alpha;

    Real lst = fallback_land_temp;

    bool use_skin = (!m_skin_lev[lev].empty() && m_skin_lev[lev][0]);
    bool drop_sst = m_ignore_sea;

    const int klo = m_geom[lev].Domain().smallEnd(2);
    const Real dz = m_geom[lev].CellSize(2);
    const bool moisture_flag = moisture_active;
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;
    const Real rdOverCp = m_rdOverCp;
    const ColumnClamp column = surf_columns(m_geom[lev], temp_surf[lev]->nGrowVect());

    for (MFIter mfi(*temp_surf[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();

        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }

        const Box source_box = state_working.boxArray()[mfi.index()];
        const int i_lower = source_box.smallEnd(0); const int i_upper = source_box.bigEnd(0);
        const int j_lower = source_box.smallEnd(1); const int j_upper = source_box.bigEnd(1);
        gtbx &= temp_surf[lev]->fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        auto temp_surf_arr = temp_surf[lev]->array(mfi);

        const auto sst_older_arr = m_sea_lev[lev][sst_idx_lo]->const_array(mfi);
        const auto sst_newer_arr = m_sea_lev[lev][sst_idx_hi]->const_array(mfi);

        const auto skin_older_arr = (use_skin) ? m_skin_lev[lev][sst_idx_lo]->const_array(mfi) :
                                            Array4<const Real> {};
        const auto skin_newer_arr = (use_skin && m_skin_lev[lev][sst_idx_hi]) ?
                                m_skin_lev[lev][sst_idx_hi]->const_array(mfi) : skin_older_arr;

        auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                  Array4<int> {};
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};

        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const bool on_land = (land_cell_mask_arr) ? (land_cell_mask_arr(i,j,k) != 0) : true;
            const auto source = atmsim_surface_temperature::pick_temp_source(
                on_land, use_skin, drop_sst);

            Real abs_temp;
            if (source == atmsim_surface_temperature::SkinTempOrigin::tsk) {
                abs_temp = skin_older_arr(i,j,k) + alpha * (skin_newer_arr(i,j,k) - skin_older_arr(i,j,k));
            } else if (source == atmsim_surface_temperature::SkinTempOrigin::sst) {
                abs_temp = oma * sst_older_arr(i,j,k) + alpha * sst_newer_arr(i,j,k);
            } else {
                temp_surf_arr(i,j,k) = lst;
                return;
            }

            const int li = column.i(i);
            const int lj = column.j(j);
            const bool authoritative = (i >= i_lower) && (i <= i_upper) && (j >= j_lower) && (j <= j_upper);

            const Real rho = cell_state_arr(li,lj,klo,ConsDensity_comp);
            const Real dens_potential = cell_state_arr(li,lj,klo,RhoPotTemp_comp);
            const Real dens_vapor = (moisture_flag && vapor_in_state)
                ? cell_state_arr(li,lj,klo,RhoMoist1_comp) : Real(0.0);
            const Real delta_z = z_field_view
                ? Evaluate_Height_AtCellCenter(li,lj,klo,z_field_view) -
                  Compute_Height_OnFace(li,lj,klo,z_field_view)
                : half_value*dz;
            const auto pressure = atmsim_surface_temperature::infer_surface_pressure(
                rho, dens_potential, dens_vapor, moisture_flag, vapor_in_state, delta_z);
            if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                atmsim_surface_temperature::log_conversion_failure(
                    fail, authoritative,
                    atmsim_surface_temperature::pressure_to_failure(pressure.error),
                    li, lj, klo, rho, dens_potential, dens_vapor, abs_temp,
                    pressure.pressure, delta_z);
                return;
            }
            Real pottemp = temp_surf_arr(i,j,k);
            if (atmsim_surface_temperature::temperature_to_potential(
                    abs_temp, pressure.pressure, rdOverCp, pottemp)) {
                temp_surf_arr(i,j,k) = pottemp;
            } else {
                atmsim_surface_temperature::log_conversion_failure(fail, authoritative, atmsim_surface_temperature::ConvertFaultCode::bad_temperature_to_potential,
                    li, lj, klo, rho, dens_potential, dens_vapor, abs_temp,
                    pressure.pressure, delta_z);
            }
        });
    }
    fill_plane_edges(lev, *temp_surf[lev]);
}

void
SurfaceBoundary::fill_tsurf_from_forcing_sea (const int& lev,
                                       const double& time_from_origin,
                                       const MultiFab& state_working,
                                       const std::unique_ptr<MultiFab>& z_phys_nd,
                                       atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    update_forcing_time_idx(time_from_origin);
    const Real surf_sst = interpolate_forcing_series(time_from_origin, 1);
    const int klo = m_geom[lev].Domain().smallEnd(2);
    const Real dz = m_geom[lev].CellSize(2);
    const bool moisture_flag = moisture_active;
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;
    const Real rdOverCp = m_rdOverCp;
    const ColumnClamp column = surf_columns(m_geom[lev], temp_surf[lev]->nGrowVect());

    for (MFIter mfi(*temp_surf[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();

        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }

        gtbx &= temp_surf[lev]->fabbox(mfi.index());
        gtbx &= state_working.fabbox(mfi.index());
        if (z_phys_nd) {
            gtbx &= amrex::convert(z_phys_nd->fabbox(mfi.index()), IntVect::TheCellVector());
        }
        if (m_land_mask_lev[lev][0]) {
            gtbx &= m_land_mask_lev[lev][0]->fabbox(mfi.index());
        }
        if (gtbx.isEmpty()) { continue; }

        auto temp_surf_arr = temp_surf[lev]->array(mfi);
        auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                  Array4<int> {};
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};

        const Box vbx = mfi.validbox();
        const int i_lower = vbx.smallEnd(0); const int i_upper = vbx.bigEnd(0);
        const int j_lower = vbx.smallEnd(1); const int j_upper = vbx.bigEnd(1);

        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const bool authoritative = (i >= i_lower) && (i <= i_upper) && (j >= j_lower) && (j <= j_upper);
            const int li = column.i(i);
            const int lj = column.j(j);
            int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(li,lj,0) : 0;
            if (!on_land) {
                const Real rho = cell_state_arr(li,lj,klo,ConsDensity_comp);
                const Real dens_potential = cell_state_arr(li,lj,klo,RhoPotTemp_comp);
                const Real dens_vapor = (moisture_flag && vapor_in_state)
                    ? cell_state_arr(li,lj,klo,RhoMoist1_comp) : Real(0.0);
                const Real delta_z = z_field_view
                    ? Evaluate_Height_AtCellCenter(li,lj,klo,z_field_view) -
                      Compute_Height_OnFace(li,lj,klo,z_field_view)
                    : half_value*dz;
                const auto pressure = atmsim_surface_temperature::infer_and_log_surface_pressure(
                    fail, authoritative, li, lj, klo, rho, dens_potential, dens_vapor,
                    moisture_flag, vapor_in_state, delta_z, surf_sst);
                if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                    return;
                }
                Real pottemp = temp_surf_arr(i,j,k);
                if (atmsim_surface_temperature::temperature_to_potential(
                        surf_sst, pressure.pressure, rdOverCp, pottemp)) {
                    temp_surf_arr(i,j,k) = pottemp;
                } else {
                    atmsim_surface_temperature::log_conversion_failure(fail, authoritative, atmsim_surface_temperature::ConvertFaultCode::bad_temperature_to_potential,
                        li, lj, klo, rho, dens_potential, dens_vapor, surf_sst,
                        pressure.pressure, delta_z);
                }
            }
        });
    }

    fill_plane_edges(lev, *temp_surf[lev]);
}

void
SurfaceBoundary::fill_qsurf_saturated (const int& lev,
                                    const MultiFab& state_working,
                                    const std::unique_ptr<MultiFab>& z_phys_nd)
{
    amrex::Gpu::DeviceScalar<atmsim_surface_temperature::ConvertFaultRecord> failure(
        atmsim_surface_temperature::ConvertFaultRecord{});
    fill_qsurf_saturated(lev, state_working, z_phys_nd, failure.dataPtr());
    atmsim_surface_temperature::halt_on_conversion_fault(
        "SurfaceBoundary fill_qsurf_saturated", lev, failure.dataValue());
}

void
SurfaceBoundary::fill_qsurf_saturated (const int& lev,
                                    const MultiFab& state_working,
                                    const std::unique_ptr<MultiFab>& z_phys_nd,
                                    atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    ParallelFor(1, [=] AMREX_GPU_DEVICE (int) noexcept
    {
        fail->bypass_qsat =
            (fail->code != static_cast<int>(atmsim_surface_temperature::ConvertFaultCode::none));
    });

    const int dir = m_face.coordDir();
    int sm_index;
    if (m_face.isLow()) {
        sm_index = m_geom[lev].Domain().smallEnd(dir);
    } else {
        sm_index = m_geom[lev].Domain().bigEnd(dir);
    }

    const Real dz = m_geom[lev].CellSize(2);
    const int ng_vert = amrex::min(state_working.nGrowVect()[2],
                                amrex::min(temp_surf[lev]->nGrowVect()[2],
                                           surface_moisture[lev]->nGrowVect()[2]));
    const bool moisture_flag = moisture_active;
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;
    const Real rdOverCp = m_rdOverCp;
    const int col_k_lo = m_geom[lev].Domain().smallEnd(2);
    const int col_k_hi = m_geom[lev].Domain().bigEnd(2);
    for (MFIter mfi(*m_land_mask_lev[lev][0]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();
        Box tbx = mfi.validbox();
        const Box tilebx = mfi.tilebox();

        tbx.setSmall(2, col_k_lo);
        tbx.setBig(2, col_k_hi);
        gtbx.setSmall(2, col_k_lo);
        gtbx.setBig(2, col_k_hi);

        if (dir == 2) {
            gtbx.makeSlab(2, sm_index);
        } else {
            gtbx.grow(2, ng_vert);
            gtbx.setSmall(dir, sm_index);
            gtbx.setBig(dir, sm_index);
        }

        if (dir == 2) {
            if (m_terrain_kind != TerrainKind::EB &&
                !m_plane_edges[lev].has_surface_source(mfi.index())) {
                continue;
            }
        } else {
            if (tbx[m_face] != sm_index || tilebx[m_face] != sm_index) {
                continue;
            }
        }

        gtbx &= temp_surf[lev]->fabbox(mfi.index());
        gtbx &= surface_moisture[lev]->fabbox(mfi.index());
        gtbx &= state_working.fabbox(mfi.index());
        if (z_phys_nd) {
            gtbx &= amrex::convert(z_phys_nd->fabbox(mfi.index()), IntVect::TheCellVector());
        }
        if (gtbx.isEmpty()) { continue; }

        auto temp_surf_arr = temp_surf[lev]->array(mfi);
        auto vapor_surf_arr = surface_moisture[lev]->array(mfi);
        auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                  Array4<int> {};
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};
        const Box source_box = state_working.boxArray()[mfi.index()];
        const int src_x_lo = source_box.smallEnd(0);
        const int src_x_hi = source_box.bigEnd(0);
        const int src_y_lo = source_box.smallEnd(1);
        const int src_y_hi = source_box.bigEnd(1);
        const int src_z_lo = source_box.smallEnd(2);
        const int src_z_hi = source_box.bigEnd(2);
        const bool z_face = (dir == 2);
        const bool minus_face_flag = m_face.isLow();

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (fail->bypass_qsat) { return; }
            int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,0) : 1;
            if (!on_land) {
                const bool authoritative = i >= src_x_lo && i <= src_x_hi &&
                                           j >= src_y_lo && j <= src_y_hi &&
                                           k >= src_z_lo && k <= src_z_hi;
                const Real rho = cell_state_arr(i,j,k,ConsDensity_comp);
                const Real dens_potential = cell_state_arr(i,j,k,RhoPotTemp_comp);
                const Real dens_vapor = (moisture_flag && vapor_in_state)
                    ? cell_state_arr(i,j,k,RhoMoist1_comp) : Real(0.0);
                Real delta_z = Real(0.0);
                if (z_face) {
                    if (z_field_view) {
                        const Real z_cc_field = Evaluate_Height_AtCellCenter(i,j,k,z_field_view);
                        const Real face_height_local = minus_face_flag
                            ? Compute_Height_OnFace(i,j,k,z_field_view)
                            : Compute_Height_OnFace(i,j,k+1,z_field_view);
                        delta_z = z_cc_field - face_height_local;
                    } else {
                        delta_z = minus_face_flag ? half_value*dz : -half_value*dz;
                    }
                }
                const Real t_surface_val = temp_surf_arr(i,j,k);
                const auto pressure = atmsim_surface_temperature::infer_and_log_surface_pressure(
                    fail, authoritative, i, j, k, rho, dens_potential, dens_vapor,
                    moisture_flag, vapor_in_state, delta_z, t_surface_val);
                if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                    return;
                }
                Real abs_temp_k = t_surface_val;
                if (atmsim_surface_temperature::potential_to_temperature(
                        t_surface_val, pressure.pressure, rdOverCp, abs_temp_k)) {
                    atmsim_satq_water(abs_temp_k, pressure.pressure * Real(0.01), vapor_surf_arr(i,j,k), saturation_formula);
                } else {
                    atmsim_surface_temperature::log_conversion_failure(fail, authoritative, atmsim_surface_temperature::ConvertFaultCode::bad_potential_to_temperature,
                        i, j, k, rho, dens_potential, dens_vapor, t_surface_val,
                        pressure.pressure, delta_z);
                }
            }
        });
    }
    fill_plane_edges(lev, *surface_moisture[lev]);
}

void
SurfaceBoundary::get_land_model_tsurf (const int& lev,
                             const MultiFab& state_working,
                             const std::unique_ptr<MultiFab>& z_phys_nd,
                             atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    const int klo = m_geom[lev].Domain().smallEnd(2);

    if (!m_use_land_model_skin_temp) {
        for (MFIter mfi(*temp_surf[lev]); mfi.isValid(); ++mfi)
        {
            Box gtbx = mfi.growntilebox();

            if (gtbx.smallEnd(2) != klo) { continue; }

            const ColumnClamp col(mfi.validbox());

            auto temp_surf_arr = temp_surf[lev]->array(mfi);
            auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                      Array4<int> {};
            const auto& land_surf_temp = *m_land_data_lev[lev][m_land_model_tsurf_idx];
            const auto& land_box = land_surf_temp.box(mfi.index());
            const int landsurf_kmax = land_box.bigEnd(2);
            const auto landsurf_arr = land_surf_temp.const_array(mfi);

            ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,k) : 1;
                if (on_land) {
                    const Real land_value = landsurf_arr(col.i(i),col.j(j),landsurf_kmax);
                    if (amrex::Math::isfinite(land_value) && land_value > Real(0.0) &&
                        land_value < landsurf_missing) {
                        temp_surf_arr(i,j,k) = land_value;
                    }
                }
            });
        }
        return;
    }

    const Real dz = m_geom[lev].CellSize(2);
    const bool moisture_flag = moisture_active;
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;
    const Real rdOverCp = m_rdOverCp;
    const bool convert = !m_land_model_tsurf_is_theta;
    const bool require_land_flux = m_has_land_model_fluxes;

    for (MFIter mfi(*temp_surf[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();

        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }
        gtbx &= temp_surf[lev]->fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        const ColumnClamp col(mfi.validbox());

        auto temp_surf_arr = temp_surf[lev]->array(mfi);
        auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                  Array4<int> {};
        const auto& land_surf_temp = *m_land_data_lev[lev][m_land_model_tsurf_idx];
        const auto& land_box = land_surf_temp.box(mfi.index());
        const int landsurf_kmax = land_box.bigEnd(2);
        const auto landsurf_arr = land_surf_temp.const_array(mfi);
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};

        const SurfaceFluxBundle land_flux = (require_land_flux) ? get_land_model_flux_view(lev, mfi)
                                                          : SurfaceFluxBundle{};

        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int li = col.i(i);
            const int lj = col.j(j);
            int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,k) : 1;
            if (!on_land) { return; }

            const Real land_value = landsurf_arr(li,lj,landsurf_kmax);
            if (!amrex::Math::isfinite(land_value) || land_value <= Real(0.0) ||
                land_value >= landsurf_missing) {
                return;
            }

            if (require_land_flux && !land_flux.valid(li,lj)) {
                return;
            }

            if (!convert) {
                temp_surf_arr(i,j,k) = land_value;
                return;
            }

            const Real rho = cell_state_arr(li,lj,klo,ConsDensity_comp);
            const Real dens_potential = cell_state_arr(li,lj,klo,RhoPotTemp_comp);
            const Real dens_vapor = (moisture_flag && vapor_in_state)
                ? cell_state_arr(li,lj,klo,RhoMoist1_comp) : Real(0.0);
            const Real delta_z = z_field_view
                ? Evaluate_Height_AtCellCenter(li,lj,klo,z_field_view) -
                  Compute_Height_OnFace(li,lj,klo,z_field_view)
                : half_value*dz;
            const auto pressure = atmsim_surface_temperature::infer_and_log_surface_pressure(
                fail, true, li, lj, klo, rho, dens_potential, dens_vapor,
                moisture_flag, vapor_in_state, delta_z, land_value);
            if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                return;
            }
            Real pottemp = temp_surf_arr(i,j,k);
            if (atmsim_surface_temperature::temperature_to_potential(
                    land_value, pressure.pressure, rdOverCp, pottemp)) {
                temp_surf_arr(i,j,k) = pottemp;
            } else {
                atmsim_surface_temperature::log_conversion_failure(fail, true, atmsim_surface_temperature::ConvertFaultCode::bad_temperature_to_potential,
                    li, lj, klo, rho, dens_potential, dens_vapor, land_value,
                    pressure.pressure, delta_z);
            }
        });
    }
}

void
SurfaceBoundary::fill_tsurf_from_coupled_sea (const int& lev,
                                           const MultiFab& state_working,
                                           const std::unique_ptr<MultiFab>& z_phys_nd,
                                           atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    if (m_coupled_sea_lev.empty() || !m_coupled_sea_lev[lev]) { return; }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_coupled_sea_lev[lev]->boxArray()       == temp_surf[lev]->boxArray() &&
        m_coupled_sea_lev[lev]->DistributionMap() == temp_surf[lev]->DistributionMap(),
        "Coupled SST layout does not match the surface-layer layout.");

    const int klo = m_geom[lev].Domain().smallEnd(2);
    const Real dz = m_geom[lev].CellSize(2);
    const bool moisture_flag = moisture_active;
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;
    const Real rdOverCp = m_rdOverCp;
    const ColumnClamp column = surf_columns(m_geom[lev], temp_surf[lev]->nGrowVect());

    if (m_coupled_sea_valid_lev[lev] == nullptr) { return; }

    const IntVect ng_padded = temp_surf[lev]->nGrowVect();
    MultiFab sst_padded(temp_surf[lev]->boxArray(), temp_surf[lev]->DistributionMap(), 1, ng_padded);
    iMultiFab sst_flag_padded(temp_surf[lev]->boxArray(), temp_surf[lev]->DistributionMap(), 1, ng_padded);
    sst_padded.setVal(zero);
    sst_flag_padded.setVal(0);
    sst_padded.ParallelCopy(*m_coupled_sea_lev[lev], 0, 0, 1, IntVect(0), ng_padded,
                          m_geom[lev].periodicity());
    sst_flag_padded.ParallelCopy(*m_coupled_sea_valid_lev[lev], 0, 0, 1, IntVect(0), ng_padded,
                            m_geom[lev].periodicity());

    for (MFIter mfi(*temp_surf[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();

        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }

        const int source_level = temp_surf[lev]->boxArray()[mfi.index()].smallEnd(2);
        gtbx &= temp_surf[lev]->fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        auto temp_surf_arr = temp_surf[lev]->array(mfi);
        auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                  Array4<int> {};
        const auto linked_sst_arr = sst_padded.const_array(mfi);
        const auto sst_flag_padded_arr       = sst_flag_padded.const_array(mfi);
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};

        const Box vbx = mfi.validbox();
        const int i_lower = vbx.smallEnd(0); const int i_upper = vbx.bigEnd(0);
        const int j_lower = vbx.smallEnd(1); const int j_upper = vbx.bigEnd(1);

        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const bool authoritative = (i >= i_lower) && (i <= i_upper) && (j >= j_lower) && (j <= j_upper);
            const int li = column.i(i);
            const int lj = column.j(j);
            int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(li,lj,0) : 1;
            if (on_land) { return; }

            if (sst_flag_padded_arr(li,lj,source_level) == 0) { return; }

            const Real rho = cell_state_arr(li,lj,klo,ConsDensity_comp);
            const Real dens_potential = cell_state_arr(li,lj,klo,RhoPotTemp_comp);
            const Real dens_vapor = (moisture_flag && vapor_in_state)
                ? cell_state_arr(li,lj,klo,RhoMoist1_comp) : Real(0.0);
            const Real delta_z = z_field_view
                ? Evaluate_Height_AtCellCenter(li,lj,klo,z_field_view) -
                  Compute_Height_OnFace(li,lj,klo,z_field_view)
                : half_value*dz;
            const Real abs_temp = linked_sst_arr(li,lj,source_level);
            const auto pressure = atmsim_surface_temperature::infer_and_log_surface_pressure(
                fail, authoritative, li, lj, klo, rho, dens_potential, dens_vapor,
                moisture_flag, vapor_in_state, delta_z, abs_temp);
            if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                return;
            }
            Real pottemp = temp_surf_arr(i,j,k);
            if (atmsim_surface_temperature::temperature_to_potential(
                    abs_temp, pressure.pressure, rdOverCp, pottemp)) {
                temp_surf_arr(i,j,k) = pottemp;
            } else {
                atmsim_surface_temperature::log_conversion_failure(fail, authoritative, atmsim_surface_temperature::ConvertFaultCode::bad_temperature_to_potential,
                    li, lj, klo, rho, dens_potential, dens_vapor, abs_temp,
                    pressure.pressure, delta_z);
            }
        });
    }
}

void
SurfaceBoundary::fill_tsurf_from_absolute (const int& lev,
                                             const double& time,
                                             const MultiFab& state_working,
                                             const std::unique_ptr<MultiFab>& z_phys_nd,
                                             atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    const Real abs_temp = surf_theta_value + surf_warm_rate * static_cast<Real>(time);
    if (surf_warm_rate != 0) {
        amrex::Print() << "Surface temp (absolute) at t=" << time << ": " << abs_temp << std::endl;
    }

    const int klo = m_geom[lev].Domain().smallEnd(2);
    const Real dz = m_geom[lev].CellSize(2);
    const bool moisture_flag = moisture_active;
    const Real rdOverCp = m_rdOverCp;
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;

    for (MFIter mfi(*temp_surf[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();
        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }
        gtbx &= temp_surf[lev]->fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        const Box vbx = mfi.validbox();
        const int i_lower = vbx.smallEnd(0); const int i_upper = vbx.bigEnd(0);
        const int j_lower = vbx.smallEnd(1); const int j_upper = vbx.bigEnd(1);

        auto temp_surf_arr = temp_surf[lev]->array(mfi);
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};

        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int li = amrex::min(amrex::max(i, i_lower), i_upper);
            const int lj = amrex::min(amrex::max(j, j_lower), j_upper);

            const Real rho = cell_state_arr(li,lj,klo,ConsDensity_comp);
            const Real dens_potential = cell_state_arr(li,lj,klo,RhoPotTemp_comp);
            const Real dens_vapor = (moisture_flag && vapor_in_state)
                ? cell_state_arr(li,lj,klo,RhoMoist1_comp) : Real(0.0);
            const Real delta_z = z_field_view
                ? Evaluate_Height_AtCellCenter(li,lj,klo,z_field_view) -
                  Compute_Height_OnFace(li,lj,klo,z_field_view)
                : half_value*dz;
            const auto pressure = atmsim_surface_temperature::infer_and_log_surface_pressure(
                fail, true, li, lj, klo, rho, dens_potential, dens_vapor,
                moisture_flag, vapor_in_state, delta_z, abs_temp);
            if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                return;
            }
            Real pottemp = temp_surf_arr(i,j,k);
            if (atmsim_surface_temperature::temperature_to_potential(
                    abs_temp, pressure.pressure, rdOverCp, pottemp)) {
                temp_surf_arr(i,j,k) = pottemp;
            } else {
                atmsim_surface_temperature::log_conversion_failure(fail, true, atmsim_surface_temperature::ConvertFaultCode::bad_temperature_to_potential,
                    li, lj, klo, rho, dens_potential, dens_vapor, abs_temp,
                    pressure.pressure, delta_z);
            }
        });
    }
}

void
SurfaceBoundary::fill_tsurf_from_skin_temp (const int& lev,
                                                const MultiFab& state_working,
                                                const std::unique_ptr<MultiFab>& z_phys_nd,
                                                atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    const MultiFab& skin_surf = *m_skin_temp_lev[lev];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        skin_surf.boxArray() == temp_surf[lev]->boxArray() &&
        skin_surf.DistributionMap() == temp_surf[lev]->DistributionMap(),
        "Skin temperature layout does not match the surface-layer layout.");

    const int klo = m_geom[lev].Domain().smallEnd(2);
    const Real dz = m_geom[lev].CellSize(2);
    const bool moisture_flag = moisture_active;
    const Real rdOverCp = m_rdOverCp;
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;

    for (MFIter mfi(*temp_surf[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();
        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }
        gtbx &= temp_surf[lev]->fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        const Box vbx = mfi.validbox();
        const int i_lower = vbx.smallEnd(0); const int i_upper = vbx.bigEnd(0);
        const int j_lower = vbx.smallEnd(1); const int j_upper = vbx.bigEnd(1);

        auto temp_surf_arr = temp_surf[lev]->array(mfi);
        auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                  Array4<int> {};
        const auto skin_surf_arr = skin_surf.const_array(mfi);
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};

        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int li = amrex::min(amrex::max(i, i_lower), i_upper);
            const int lj = amrex::min(amrex::max(j, j_lower), j_upper);
            const int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(li,lj,0) : 1;
            if (!on_land) { return; }

            const Real rho = cell_state_arr(li,lj,klo,ConsDensity_comp);
            const Real dens_potential = cell_state_arr(li,lj,klo,RhoPotTemp_comp);
            const Real dens_vapor = (moisture_flag && vapor_in_state)
                ? cell_state_arr(li,lj,klo,RhoMoist1_comp) : Real(0.0);
            const Real delta_z = z_field_view
                ? Evaluate_Height_AtCellCenter(li,lj,klo,z_field_view) -
                  Compute_Height_OnFace(li,lj,klo,z_field_view)
                : half_value*dz;
            const Real t_skin_mf = skin_surf_arr(li,lj,k);
            const auto pressure = atmsim_surface_temperature::infer_and_log_surface_pressure(
                fail, true, li, lj, klo, rho, dens_potential, dens_vapor,
                moisture_flag, vapor_in_state, delta_z, t_skin_mf);
            if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                return;
            }
            Real pottemp = temp_surf_arr(i,j,k);
            if (atmsim_surface_temperature::temperature_to_potential(
                    t_skin_mf, pressure.pressure, rdOverCp, pottemp)) {
                temp_surf_arr(i,j,k) = pottemp;
            } else {
                atmsim_surface_temperature::log_conversion_failure(fail, true, atmsim_surface_temperature::ConvertFaultCode::bad_temperature_to_potential,
                    li, lj, klo, rho, dens_potential, dens_vapor, t_skin_mf,
                    pressure.pressure, delta_z);
            }
        });
    }
}

void
SurfaceBoundary::fill_qsurf_from_skin_humidity (const int& lev,
                                             const MultiFab& state_working,
                                             const std::unique_ptr<MultiFab>& z_phys_nd)
{
    amrex::Gpu::DeviceScalar<atmsim_surface_temperature::ConvertFaultRecord> failure(
        atmsim_surface_temperature::ConvertFaultRecord{});
    fill_qsurf_from_skin_humidity(lev, state_working, z_phys_nd, failure.dataPtr());
    atmsim_surface_temperature::halt_on_conversion_fault(
        "SurfaceBoundary fill_qsurf_from_skin_humidity", lev, failure.dataValue());
}

void
SurfaceBoundary::fill_qsurf_from_skin_humidity (const int& lev,
                                             const MultiFab& state_working,
                                             const std::unique_ptr<MultiFab>& z_phys_nd,
                                             atmsim_surface_temperature::ConvertFaultRecord* fail)
{
    using namespace atmsim_surface_moisture;
    const MultiFab& skin_surf = *m_skin_temp_lev[lev];
    const MultiFab& humidity_in = *m_skin_humidity_lev[lev];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        skin_surf.boxArray() == surface_moisture[lev]->boxArray() &&
        skin_surf.DistributionMap() == surface_moisture[lev]->DistributionMap() &&
        humidity_in.boxArray() == surface_moisture[lev]->boxArray() &&
        humidity_in.DistributionMap() == surface_moisture[lev]->DistributionMap() &&
        humidity_in.nComp() >= MoistFieldCount,
        "Skin temperature or humidity_in layout does not match the surface-layer layout.");

    const int klo = m_geom[lev].Domain().smallEnd(2);
    const Real dz = m_geom[lev].CellSize(2);
    const bool vapor_in_state = state_working.nComp() > RhoMoist1_comp;
    const bool with_resistance = m_skin_humidity_resist_lev[lev] != 0;
    MultiFab* ground_fraction = (with_resistance && lev < static_cast<int>(m_skin_ground_fraction_lev.size()))
                           ? m_skin_ground_fraction_lev[lev] : nullptr;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ground_fraction == nullptr || (ground_fraction->boxArray() == humidity_in.boxArray() &&
                                    ground_fraction->DistributionMap() == humidity_in.DistributionMap()),
        "The bare-soil share of the latent heat is not on the layout of the skin_surf humidity_in.");
    const auto *const mixr_avg_ptr  = m_averager.get_layer_mean(lev, 4);
    const auto *const speed_avg_ptr  = m_averager.get_layer_mean(lev, 6);
    const auto *const ref_height_ptr = m_averager.get_ref_height(lev);
    const stability_funcs stab_fns = m_stability;
    constexpr Real min_speed = similarity_min_speed;

    for (MFIter mfi(*surface_moisture[lev]); mfi.isValid(); ++mfi)
    {
        Box gtbx = mfi.growntilebox();
        if (gtbx.smallEnd(2) != klo ||
            !m_plane_edges[lev].has_surface_source(mfi.index())) {
            continue;
        }
        gtbx &= surface_moisture[lev]->fabbox(mfi.index());
        if (gtbx.isEmpty()) { continue; }

        const Box vbx = mfi.validbox();
        const int i_lower = vbx.smallEnd(0); const int i_upper = vbx.bigEnd(0);
        const int j_lower = vbx.smallEnd(1); const int j_upper = vbx.bigEnd(1);

        auto vapor_surf_arr = surface_moisture[lev]->array(mfi);
        auto land_cell_mask_arr  = (m_land_mask_lev[lev][0]) ? m_land_mask_lev[lev][0]->array(mfi) :
                                                  Array4<int> {};
        const auto skin_surf_arr = skin_surf.const_array(mfi);
        const auto wetness_arr = humidity_in.const_array(mfi);
        const auto ground_frac_arr = ground_fraction ? ground_fraction->array(mfi) : Array4<Real>{};
        const auto cell_state_arr = state_working.const_array(mfi);
        const auto z_field_view    = (z_phys_nd) ? z_phys_nd->const_array(mfi) :
                                            Array4<const Real> {};
        const auto vapor_mean_arr  = mixr_avg_ptr->const_array(mfi);
        const auto speed_mean_arr  = speed_avg_ptr->const_array(mfi);
        const auto ref_dist_arr = ref_height_ptr->const_array(mfi);
        const auto rough_arr   = z_0[lev].const_array(mfi);
        const auto ustar_cell_view = u_scale[lev]->const_array(mfi);
        const auto obukhov_mo_len_arr = mo_len[lev]->const_array(mfi);

        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const int li = amrex::min(amrex::max(i, i_lower), i_upper);
            const int lj = amrex::min(amrex::max(j, j_lower), j_upper);
            const int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(li,lj,0) : 1;
            if (!on_land) { return; }
            if (!vapor_in_state) {
                atmsim_surface_temperature::log_conversion_failure(fail, true, atmsim_surface_temperature::ConvertFaultCode::no_vapor_slot, li, lj, klo);
                return;
            }

            const Real rho = cell_state_arr(li,lj,klo,ConsDensity_comp);
            const Real dens_potential = cell_state_arr(li,lj,klo,RhoPotTemp_comp);
            const Real dens_vapor = cell_state_arr(li,lj,klo,RhoMoist1_comp);
            const Real delta_z = z_field_view
                ? Evaluate_Height_AtCellCenter(li,lj,klo,z_field_view) -
                  Compute_Height_OnFace(li,lj,klo,z_field_view)
                : half_value*dz;
            const Real t_skin_mf = skin_surf_arr(li,lj,k);
            const Real air_mixr = vapor_mean_arr(li,lj,k);
            const auto pressure = atmsim_surface_temperature::infer_and_log_surface_pressure(
                fail, true, li, lj, klo, rho, dens_potential, dens_vapor,
                true, vapor_in_state, delta_z, t_skin_mf);
            if (pressure.error != atmsim_surface_temperature::PressureDiagCode::none) {
                return;
            }
            if (!amrex::Math::isfinite(air_mixr)) {
                atmsim_surface_temperature::log_conversion_failure(fail, true, atmsim_surface_temperature::ConvertFaultCode::bad_air_mixr, li, lj, klo,
                    rho, dens_potential, dens_vapor, t_skin_mf, pressure.pressure, delta_z, air_mixr);
                return;
            }
            if (!atmsim_surface_temperature::usable_temperature(t_skin_mf)) {
                atmsim_surface_temperature::log_conversion_failure(fail, true, atmsim_surface_temperature::ConvertFaultCode::bad_skin_kelvin, li, lj, klo,
                    rho, dens_potential, dens_vapor, t_skin_mf, pressure.pressure, delta_z);
                return;
            }
            Real sat_mixr = Real(0.0);
            atmsim_satq_water(t_skin_mf, pressure.pressure * Real(0.01), sat_mixr, saturation_formula);

            Real surf_mixr_value = Real(0.0);
            if (with_resistance) {
                const Real r_a = aero_resistance(
                    stab_fns, ref_dist_arr(li,lj,k), rough_arr(li,lj,k), ustar_cell_view(li,lj,k),
                    obukhov_mo_len_arr(li,lj,k), speed_mean_arr(li,lj,k), min_speed, VON_KARMAN, sentinel_large_value);
                const Real r_c = canopy_stomatal_resistance(
                    wetness_arr(li,lj,k,CanopyStomatalBase),
                    wetness_arr(li,lj,k,VpdSensitivity), sat_mixr, air_mixr);
                surf_mixr_value = two_source_blend_mixr(
                    r_a, r_c, wetness_arr(li,lj,k,SoilEvapBarrier),
                    wetness_arr(li,lj,k,VegCover), sat_mixr,
                    wetness_arr(li,lj,k,SoilSurfaceHumidity), air_mixr);
                if (ground_frac_arr && i == li && j == lj) {
                    ground_frac_arr(i,j,k) = two_source_ground_frac(
                        r_a, r_c, wetness_arr(li,lj,k,SoilEvapBarrier),
                        wetness_arr(li,lj,k,VegCover), sat_mixr,
                        wetness_arr(li,lj,k,SoilSurfaceHumidity), air_mixr);
                }
            } else {
                surf_mixr_value = beta_blend_mixr(wetness_arr(li,lj,k,SoilMoistScale), sat_mixr, air_mixr);
            }
            if (!amrex::Math::isfinite(surf_mixr_value)) {
                atmsim_surface_temperature::log_conversion_failure(fail, true, atmsim_surface_temperature::ConvertFaultCode::bad_surf_mixr, li, lj, klo,
                    rho, cell_state_arr(li,lj,klo,RhoPotTemp_comp), cell_state_arr(li,lj,klo,RhoMoist1_comp),
                    t_skin_mf, pressure.pressure, delta_z, air_mixr);
                return;
            }
            vapor_surf_arr(i,j,k) = surf_mixr_value;
        });
    }
}

void
SurfaceBoundary::update_bl_height (const int& lev,
                           Vector<Vector<MultiFab>>& vars,
                           MultiFab* z_phys_center,
                           const MoistureSlots& humid_indices)
{
    BL_PROFILE("SurfaceBoundary::update_bl_height()");
    if (layer_height_mode == BLHeightMethod::TWOHALF) {
        PBL_DEPTH_CALC estimator;
        compute_bl_height(lev, vars, z_phys_center, estimator, humid_indices);
    } else if (layer_height_mode == BLHeightMethod::TWOHALF_EDMF ||
               layer_height_mode == BLHeightMethod::YSU || layer_height_mode == BLHeightMethod::MRF)
    {
    }
}

void
SurfaceBoundary::set_bl_height (const int& lev, const amrex::MultiFab& bl_height_in)
{
    AMREX_ALWAYS_ASSERT(bl_height[lev]);
    MultiFab& dst = *bl_height[lev];

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        bl_height_in.size() == dst.size() && bl_height_in.DistributionMap() == dst.DistributionMap(),
        "SurfaceBoundary::set_bl_height: the PBL height must be on the grids of the surface layer");

    std::unique_ptr<MultiFab> crse;
    if (lev > 0 && bl_height[lev-1]) {
        crse = std::make_unique<MultiFab>(dst.boxArray(), dst.DistributionMap(), 1, dst.nGrowVect());
        inject_bl_height_from_coarser(lev, *crse);
    }
    const Geometry& geom = m_geom[lev];
    const ColumnClamp domain_clamp(geom.Domain());
    const bool wrap_along_x = geom.isPeriodic(0);
    const bool wrap_along_y = geom.isPeriodic(1);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box gtbx = mfi.growntilebox();
        const Box& vbx = mfi.validbox();
        const Box& sbx = bl_height_in.box(mfi.index());
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            sbx.smallEnd(0) == vbx.smallEnd(0) && sbx.bigEnd(0) == vbx.bigEnd(0) &&
            sbx.smallEnd(1) == vbx.smallEnd(1) && sbx.bigEnd(1) == vbx.bigEnd(1),
            "SurfaceBoundary::set_bl_height: the PBL height must be on the grids of the surface layer");

        const ColumnClamp col(sbx);
        const int klo = sbx.smallEnd(2);
        const int khi = sbx.bigEnd(2);

        const Array4<      Real> pblh_target = dst.array(mfi);
        const Array4<const Real> layer_top_src = bl_height_in.const_array(mfi);
        const Array4<const Real> pblh_coarse = (crse) ? crse->const_array(mfi) : Array4<const Real>{};
        ParallelFor(gtbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int li = col.i(i);
            const int lj = col.j(j);
            const int lk = amrex::min(amrex::max(k, klo), khi);
            Real h = layer_top_src(li,lj,lk);
            const bool inside = (wrap_along_x || domain_clamp.i(i) == i) && (wrap_along_y || domain_clamp.j(j) == j);
            if (pblh_coarse && inside && (li != i || lj != j) && pblh_is_valid(pblh_coarse(i,j,k))) {
                h = pblh_coarse(i,j,k);
            }
            pblh_target(i,j,k) = h;
        });
    }
    fill_plane_edges(lev, dst);

    if (m_terrain_kind == TerrainKind::EB && (!wrap_along_x || !wrap_along_y)) {
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box gtbx = mfi.growntilebox();
            const Array4<Real> pblh_target = dst.array(mfi);
            ParallelFor(gtbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int ci = (wrap_along_x) ? i : domain_clamp.i(i);
                const int cj = (wrap_along_y) ? j : domain_clamp.j(j);
                if (ci != i || cj != j) {
                    pblh_target(i,j,k) = pblh_target(ci,cj,k);
                }
            });
        }
    }
}

template <typename BLHeightEstimator>
void
SurfaceBoundary::compute_bl_height (const int& lev,
                            Vector<Vector<MultiFab>>& vars,
                            MultiFab* z_phys_center,
                            const BLHeightEstimator& est,
                            const MoistureSlots& humid_indices)
{
    const MultiFab& cons = vars[lev][Vars::cons];
    const iMultiFab* land_flag = m_land_mask_lev[lev][0];

    if (static_cast<int>(m_bl_height_profiles.size()) <= lev) { m_bl_height_profiles.resize(lev+1); }
    if (m_bl_height_profiles[lev].ba != cons.boxArray() ||
        m_bl_height_profiles[lev].dm != cons.DistributionMap()) {
        define_bl_height_profiles(lev, cons.boxArray(), cons.DistributionMap());
    }
    const BLHeightProfiles& cols = m_bl_height_profiles[lev];

    if (lev > 0 && !cols.spans_full_depth && m_face.coordDir() == 2 && m_face.isLow() &&
        m_terrain_kind != TerrainKind::EB) {
        fill_bl_height_from_coarser(lev);
        return;
    }

    if (!cols.needed) {
        est.compute_bl_height(m_geom[lev], z_phys_center, bl_height[lev].get(), cons, land_flag, humid_indices);
        return;
    }

    bl_height[lev]->setVal(zero);
    if (cols.ba_profile.empty()) { return; }

    const Periodicity period = m_geom[lev].periodicity();

    int q_hi = -1;
    for (const int q : {humid_indices.qv, humid_indices.qc, humid_indices.qi,
                        humid_indices.qr, humid_indices.qs, humid_indices.qg}) {
        AMREX_ALWAYS_ASSERT((q < 0) || ((q > RhoTurbEnergy_comp) && (q < cons.nComp())));
        q_hi = std::max(q_hi, q);
    }
    const int column_ncomp = std::max(RhoTurbEnergy_comp+1, q_hi+1);

    const IntVect pblh_ng = bl_height[lev]->nGrowVect();
    const IntVect column_ng = elemwiseMax(pblh_ng, IntVect(AMREX_D_DECL(0,0,1)));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cons.nGrowVect().allGE(column_ng),
        "sim.most.pblh_calc = TWOHALF on grids that do not all start at the ground needs the "
        "state to carry at least the ghost cells of the surface-layer fields, and one in z.");

    MultiFab column_state(cols.ba_profile, cols.dm_profile, column_ncomp, column_ng);
    for (const IntVect& ng_src : {column_ng, IntVect(0)}) {
        column_state.ParallelCopy(cons, 0, 0, column_ncomp, ng_src, column_ng, period);
    }

    std::unique_ptr<MultiFab> cell_height_col;
    if (z_phys_center) {
        const IntVect ng_vert = z_phys_center->nGrowVect();
        cell_height_col = std::make_unique<MultiFab>(cols.ba_profile, cols.dm_profile, 1, ng_vert);
        cell_height_col->ParallelCopy(*z_phys_center, 0, 0, 1, ng_vert, ng_vert, period);
        cell_height_col->ParallelCopy(*z_phys_center, 0, 0, 1, IntVect(0), ng_vert, period);
    }

    std::unique_ptr<iMultiFab> land_mask_col;
    if (land_flag) {
        land_mask_col = std::make_unique<iMultiFab>(cols.ba_footprint, cols.dm_profile, 1, pblh_ng);
        land_mask_col->setVal(1);
        land_mask_col->ParallelCopy(*land_flag, 0, 0, 1, elemwiseMin(land_flag->nGrowVect(), pblh_ng), pblh_ng, period);
        land_mask_col->ParallelCopy(*land_flag, 0, 0, 1, IntVect(0), pblh_ng, period);
    }

    MultiFab pblh_column(cols.ba_footprint, cols.dm_profile, 1, pblh_ng);
    est.compute_bl_height(m_geom[lev], cell_height_col.get(), &pblh_column, column_state, land_mask_col.get(), humid_indices);

    bl_height[lev]->ParallelCopy(pblh_column, 0, 0, 1, pblh_ng, pblh_ng, period);
    bl_height[lev]->setVal(zero, 0, 1, 0);
    bl_height[lev]->ParallelCopy(pblh_column, 0, 0, 1, IntVect(0), IntVect(0), period);
    bl_height[lev]->FillBoundary(period);
}

void
SurfaceBoundary::define_bl_height_profiles (const int& lev,
                                   const BoxArray& ba,
                                   const DistributionMapping& dm)
{
    BLHeightProfiles& cols = m_bl_height_profiles[lev];
    cols = BLHeightProfiles{};
    cols.ba = ba;
    cols.dm = dm;

    const int bottom_cell_k = m_geom[lev].Domain().smallEnd(2);
    const int top_face_k    = m_geom[lev].Domain().bigEnd(2);
    for (int ib = 0; ib < ba.size(); ++ib) {
        if (ba[ib].smallEnd(2) != bottom_cell_k) { cols.needed = true; }
    }

    const BoxArray z_merged_boxes = merge_boxes_vertical(ba);
    for (int ib = 0; ib < z_merged_boxes.size(); ++ib) {
        if (z_merged_boxes[ib].smallEnd(2) != bottom_cell_k || z_merged_boxes[ib].bigEnd(2) != top_face_k) { cols.spans_full_depth = false; }
    }
    if (!cols.needed) { return; }

    if (m_terrain_kind == TerrainKind::EB) {
        Abort("sim.most.pblh_calc = TWOHALF with EB needs every grid at level " + std::to_string(lev) +
              " to start at the bottom of the domain: the PBL height is written into the lowest "
              "plane of each grid.  Choose grids that are not decomposed in z "
              "(amr.max_grid_size_z) and refined regions that reach the ground.");
    }

    BoxList column_boxes(IndexType::TheCellType());
    BoxList column_boxes_2d(IndexType::TheCellType());
    Vector<int> pmap;
    for (int ib = 0; ib < z_merged_boxes.size(); ++ib) {
        const Box& b = z_merged_boxes[ib];
        if (b.smallEnd(2) != bottom_cell_k) { continue; }
        const auto& owners = ba.intersections(Box(b.smallEnd(), b.smallEnd()));
        AMREX_ALWAYS_ASSERT(!owners.empty());
        Box b2d(b);
        b2d.setRange(2, bottom_cell_k);
        column_boxes.push_back(b);
        column_boxes_2d.push_back(b2d);
        pmap.push_back(dm[owners[0].first]);
    }
    if (column_boxes.isEmpty()) { return; }

    cols.ba_profile   = BoxArray(std::move(column_boxes));
    cols.ba_footprint = BoxArray(std::move(column_boxes_2d));
    cols.dm_profile   = DistributionMapping(std::move(pmap));

    cols.hold_profile.define(cols.ba_profile, cols.dm_profile, 1, 0, MFInfo().SetAlloc(false));
    cols.hold_footprint.define(cols.ba_footprint, cols.dm_profile, 1, 0, MFInfo().SetAlloc(false));
}

void
SurfaceBoundary::fill_bl_height_from_coarser (const int& lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0 && bl_height[lev]);
    inject_bl_height_from_coarser(lev, *bl_height[lev]);
    fill_plane_edges(lev, *bl_height[lev]);
}

void
SurfaceBoundary::inject_bl_height_from_coarser (const int& lev, MultiFab& fine) const
{
    AMREX_ALWAYS_ASSERT(lev > 0 && bl_height[lev-1]);
    const Geometry& geom_f = m_geom[lev];
    const Geometry& geom_c = m_geom[lev-1];
    const IntVect rr(AMREX_D_DECL(static_cast<int>(std::lround(geom_c.CellSize(0) / geom_f.CellSize(0))),
                                  static_cast<int>(std::lround(geom_c.CellSize(1) / geom_f.CellSize(1))),
                                  1));

    const MultiFab& crse = *bl_height[lev-1];

    const IntVect fine_ng = fine.nGrowVect();
    const IntVect ng_c(AMREX_D_DECL((fine_ng[0] + rr[0] - 1) / rr[0], (fine_ng[1] + rr[1] - 1) / rr[1], fine_ng[2]));
    MultiFab coarse_on_fine(amrex::coarsen(fine.boxArray(), rr), fine.DistributionMap(), 1, ng_c);
    coarse_on_fine.setVal(zero);
    for (const IntVect& ng_src : {crse.nGrowVect(), IntVect(0)}) {
        coarse_on_fine.ParallelCopy(crse, 0, 0, 1, elemwiseMin(ng_src, ng_c), ng_c, geom_c.periodicity());
    }

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.growntilebox();
        const Array4<Real> f = fine.array(mfi);
        const Array4<Real const> c = coarse_on_fine.const_array(mfi);
        const int rx = rr[0];
        const int ry = rr[1];
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            f(i,j,k) = c(amrex::coarsen(i,rx), amrex::coarsen(j,ry), k);
        });
    }
}

void
SurfaceBoundary::init_tke_from_u_scale (const int& lev,
                                   MultiFab& cons,
                                   const std::unique_ptr<MultiFab>& z_phys_nd,
                                   const Real tke_scale,
                                   const Real tke_depth)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<int>(m_face) == Orientation::zlo(),
        "TKE initialization from surface-layer ustar is supported only on the z-low face.");

    Print() << "Initializing TKE from surface layer ustar on level " << lev << std::endl;

    const int klo = m_geom[lev].Domain().smallEnd(2);
    Box region_lo = u_scale[lev]->boxArray().minimalBox();
    FArrayBox fric_vel_lo(region_lo, 1, The_Pinned_Arena()); fric_vel_lo.setVal<RunOn::Host>(0);
    FArrayBox surf_height_lo(region_lo, 1, The_Pinned_Arena()); surf_height_lo.setVal<RunOn::Host>(0);
    Real* fric_vel_ptr = fric_vel_lo.dataPtr();
    Real* surf_height_ptr = surf_height_lo.dataPtr();
    for (MFIter mfi(cons); mfi.isValid(); ++mfi)
    {
        Box vbx = mfi.validbox();
        if (vbx.smallEnd(2) != klo) { continue; }
        vbx.makeSlab(2,0);

        auto const& sfc_ustar_view = u_scale[lev]->const_array(mfi);
        auto        fric_vel_all = fric_vel_lo.array();

        auto const& z_nodal_arr = z_phys_nd->const_array(mfi);
        auto        surf_height_all = surf_height_lo.array();

        ParallelFor(vbx, [=] AMREX_GPU_DEVICE(int i, int j, int ) noexcept
        {
            fric_vel_all(i,j,0) = sfc_ustar_view(i,j,0);
            surf_height_all(i,j,0) = fourth * ( z_nodal_arr(i  ,j  ,klo) + z_nodal_arr(i+1,j  ,klo)
                                       + z_nodal_arr(i  ,j+1,klo) + z_nodal_arr(i+1,j+1,klo) );
        });
    }
    Gpu::streamSynchronize();
    ParallelDescriptor::ReduceRealSum(fric_vel_ptr, static_cast<int>(region_lo.numPts()));
    ParallelDescriptor::ReduceRealSum(surf_height_ptr, static_cast<int>(region_lo.numPts()));

    constexpr Real small = Real(0.01);
    for (MFIter mfi(cons); mfi.isValid(); ++mfi)
    {
        Box vbx  = mfi.validbox();

        auto const& sfc_ustar_view = fric_vel_lo.const_array();
        auto const& surf_height_arr = surf_height_lo.const_array();
        auto const& z_nodal_arr = z_phys_nd->const_array(mfi);

        auto const& cell_state_arr   = cons.array(mfi);

        ParallelFor(vbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Real rho  = cell_state_arr(i, j, k, ConsDensity_comp);
            Real ust  = sfc_ustar_view(i, j, 0);
            Real tke_init_val = tke_scale * ust * ust;
            Real agl_height = Evaluate_Height_AtCellCenter(i, j, k, z_nodal_arr) - surf_height_arr(i,j,0);

            cell_state_arr(i, j, k, RhoTurbEnergy_comp) = rho * tke_init_val * std::max(
                (ust * tke_depth - agl_height) / (std::max(ust, small) * tke_depth),
                small);
        });
    }
}


void
SurfaceBoundary::read_roughness_file (const int& lev,
                                     const std::string& fname)
{
    const bool is_eb = m_terrain_kind == TerrainKind::EB;
    if (!fname.empty()) {
        Gpu::HostVector<Real> m_x,m_y,m_roughness;
        if (ParallelDescriptor::IOProcessor()) {
            Print()<<"Reading SIMILARITY rough_len file at level " << lev << " : " << fname << std::endl;
            std::ifstream file(fname);
            if (!file.is_open()) {
                Abort("Could not open the SIMILARITY rough_len file \"" + fname + "\" given as "
                      "sim.most.roughness_file_name -- please check the file name in the inputs file");
            }
            if (is_eb) {
                m_roughness = load_eb_roughness(file, fname, m_geom[lev], lev);
            } else {
                Real first_num,second_num,third_num;
                while(file>>first_num>>second_num>>third_num){
                    m_x.push_back(first_num);
                    m_y.push_back(second_num);
                    m_roughness.push_back(third_num);
                }

                AMREX_ALWAYS_ASSERT(m_x.size() == m_y.size());
                AMREX_ALWAYS_ASSERT(m_x.size() == m_roughness.size());

                if (m_x.empty()) {
                    Abort("The SIMILARITY rough_len file \"" + fname + "\" holds no (x, y, z0) triples");
                }
            }
            file.close();
        }

        int ioproc = ParallelDescriptor::IOProcessorNumber();
        int node_count = static_cast<int>(m_roughness.size());
        ParallelDescriptor::Bcast(&node_count, 1, ioproc);

        if (!ParallelDescriptor::IOProcessor()) {
            if (!is_eb) {
                m_x.resize(node_count);
                m_y.resize(node_count);
            }
            m_roughness.resize(node_count);
        }
        if (!is_eb) {
            ParallelDescriptor::Bcast(m_x.data() , node_count, ioproc);
            ParallelDescriptor::Bcast(m_y.data() , node_count, ioproc);
        }
        ParallelDescriptor::Bcast(m_roughness.data(), node_count, ioproc);

        if (!is_eb) {
            const Box& dom = m_geom[lev].Domain();
            const int node_count_needed = dom.bigEnd(0) + dom.bigEnd(1) * (dom.length(0)+1) + 1;
            if (node_count < node_count_needed) {
                Abort("The SIMILARITY rough_len file \"" + fname + "\" holds " + std::to_string(node_count) +
                      " values but the grid at level " + std::to_string(lev) + " needs at least " +
                      std::to_string(node_count_needed) + " -- is this file written for this grid?");
            }
        }

        Gpu::DeviceVector<Real> d_x(is_eb ? 0 : node_count),d_y(is_eb ? 0 : node_count),d_roughness(node_count);
        if (!is_eb) {
            Gpu::copy(Gpu::hostToDevice, m_x.begin(), m_x.end(), d_x.begin());
            Gpu::copy(Gpu::hostToDevice, m_y.begin(), m_y.end(), d_y.begin());
        }
        Gpu::copy(Gpu::hostToDevice, m_roughness.begin(), m_roughness.end(), d_roughness.begin());
        Real* xp  = d_x.data();
        Real* yp  = d_y.data();
        Real* z0p = d_roughness.data();

        const int klo = m_geom[lev].Domain().smallEnd(2);
        for (MFIter mfi(z_0[lev]); mfi.isValid(); ++mfi)
        {
            Box gtbx = is_eb ? mfi.fabbox() : mfi.growntilebox();

            if (!is_eb && gtbx.smallEnd(2) != klo) { continue; }

            Real tol = Real(1.0e-4);
            auto dx = m_geom[lev].CellSizeArray();
            auto domain_origin = m_geom[lev].ProbLoArray();
            int ilo = m_geom[lev].Domain().smallEnd(0);
            int jlo = m_geom[lev].Domain().smallEnd(1);
            int ihi = m_geom[lev].Domain().bigEnd(0);
            int jhi = m_geom[lev].Domain().bigEnd(1);
            const int file_i_base = is_eb ? ilo : 0;
            const int file_j_base = is_eb ? jlo : 0;
            const int file_row_len = is_eb ? ihi-ilo+1 : ihi-ilo+2;

            Array4<Real> const& rough_arr = z_0[lev].array(mfi);
            ParallelFor(gtbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                int ii = amrex::Clamp(i,ilo,ihi) - file_i_base;
                int jj = amrex::Clamp(j,jlo,jhi) - file_j_base;
                const int roughness_lvl = is_eb ? k : klo;
                const int inode = ii + jj * file_row_len;
                if (is_eb) {
                    rough_arr(i,j,k) = z0p[inode];
                    return;
                }

                Real x = domain_origin[0]  + ii  * dx[0];
                Real y = domain_origin[1]  + jj  * dx[1];
                if (std::sqrt(amrex::Math::powi<2>(x-xp[inode])+amrex::Math::powi<2>(y-yp[inode])) < tol) {
                    rough_arr(i,j,roughness_lvl) = z0p[inode];
                } else {
                    Real roughness_loc = zero;
                    bool found = false;
                    for (int n=0; n<node_count; ++n) {
                        Real delta=std::sqrt(amrex::Math::powi<2>(x-xp[n])+amrex::Math::powi<2>(y-yp[n]));
                        if (delta < tol) {
                            found = true;
                            roughness_loc = z0p[n];
                            break;
                        }
                    }
                    AMREX_ASSERT_WITH_MESSAGE(found, "Location read from terrain file does not match the grid!");
                    amrex::ignore_unused(found);
                    rough_arr(i,j,roughness_lvl) = roughness_loc;
                }
            });
        }
    } else {
        AMREX_ALWAYS_ASSERT(lev > 0);

        Print()<<"Interpolating SIMILARITY rough_len at level " << lev << std::endl;

        Vector<int> bc_lo(3,AtmSimBCType::foextrap);
        Vector<int> bc_hi(3,AtmSimBCType::foextrap);
        Vector<BCRec> bcr; bcr.push_back(BCRec(bc_lo.data(),bc_hi.data()));

        IntVect ratio;
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            ratio[idim] = m_geom[lev].Domain().length(idim) / m_geom[0].Domain().length(idim);
        }
        if (!is_eb) { ratio[2] = 1; }

        MFInterpolater* interp = &mf_cell_cons_interp;
        GpuBndryFuncFab<FabFillNoOp> bndry_func(FabFillNoOp{});
        PhysBCFunct<GpuBndryFuncFab<FabFillNoOp>>
            cbc(m_geom[0], bcr, bndry_func), fbc(m_geom[lev], bcr, bndry_func);
        InterpFromCoarseLevel(z_0[lev], z_0[lev].nGrowVect(), Real(0.0),
                             z_0[0], 0, 0, 1, m_geom[0], m_geom[lev],
                             cbc, 0, fbc, 0, ratio, interp, bcr, 0);
    }

    if (m_terrain_kind == TerrainKind::EB || m_face.coordDir() == 2) {
        fill_plane_edges(lev, z_0[lev]);
    }
}

amrex::Vector<amrex::Vector<amrex::Real>>
SurfaceBoundary::read_table (const std::string &fname, const int skip_lines)
{
    std::ifstream ifs(fname);
    if (!ifs.is_open())
    {
        amrex::Error("Error opening input file " + fname);
    }

    amrex::Vector<amrex::Vector<amrex::Real>> text_table;
    std::string line;
    int nlines = 0;
    int ncols = -1;

    const auto report_col_error = [](const std::string &failing_file, int lineno, int cols, int required_columns) {
        amrex::Error("Error reading file '" + failing_file + "': expected line " +
                     std::to_string(lineno) + " to have " + std::to_string(required_columns) +
                     " columns, but got " + std::to_string(cols));
    };

    while (std::getline(ifs, line))
    {
        nlines++;
        if (nlines <= skip_lines) continue;
        if (line.empty()) continue;

        std::istringstream iss(line);

        amrex::Real tmp;
        if (ncols == -1) {
            int j = 0;
            while (iss >> tmp) {
                text_table.push_back(amrex::Vector<amrex::Real>());
                j+= 1;
            }

            ncols = j;
            iss = std::istringstream(line);
        }

        int j = 0;
        while (iss >> tmp) {
            if (j >= ncols) {
                report_col_error(fname, nlines, j+1, ncols);
            }
            text_table[j].push_back(tmp);
            j+= 1;
        }

        if (j != ncols) {
            report_col_error(fname, nlines, j, ncols);
        }
    }
    if (ifs.bad()) {
        amrex::Error("Error reading file '" + fname + "' after line " + std::to_string(nlines));
    }

    ifs.close();

    return text_table;
}
