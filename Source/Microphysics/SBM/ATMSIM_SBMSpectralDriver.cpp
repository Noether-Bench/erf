#include "ATMSIM_SBMSpectralDriver.H"
#include "ATMSIM_SBMAMRSeamLedger.H"
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
#include "ATMSIM_SBMAMRVerify.H"
#endif

#include "ATMSIM_SBMRebin.H"
#include "ATMSIM_SBMRestart.H"
#include "ATMSIM_SBMAMRTime.H"
#include "AncillaryState/ATMSIM_AuxiliaryMappedTransport.H"
#include "AtmSim_IndexMap.H"
#include "Advection/AtmSim_AdvectionSrcForScalars.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace atmsim_sbm {
namespace atmsim_detail_SBMTransport {

using amrex::Array4;
using amrex::GpuArray;
using amrex::MultiFab;
using amrex::Real;
using DirFaceViews = GpuArray<Array4<const Real>, AMREX_SPACEDIM>;

struct GpuGroupRecord
{
    int constraint_begin_index{0};
    int linear_form_count{0};
    int bound_begin_index{0};
    int bound_count{0};
    int chunk_slot{0};
    int group_pos_index{0};
    int ratio_slot_count{0};
    int ratio_slot_base{0};
    int primary_reserve{0};
    int primary_mass_slot{-1};
    int primary_number_slot{-1};
    Real primary_mass_coefficient{Real(0.0)};
    Real primary_number_coefficient{Real(0.0)};
};

struct PairedGroup
{
    int member_begin_index{0};
    int member_count{0};
    int form_begin_index{0};
    int form_count{0};
};

struct PropertyBound
{
    int property_global_index{-1};
    int driver_global_index{-1};
    int property_local_index{-1};
    int driver_local_index{-1};
    Real lower_limit{Real(0.0)};
    Real upper_limit{Real(0.0)};
    int has_lower_limit{0};
    int has_upper_limit{0};
};

bool
is_paired_form (const ConstraintBundle& group, const SBMSchema& layout,
                       const int constraint_ordinal)
{
    const auto& id =
        group.constraints.at(static_cast<std::size_t>(constraint_ordinal)).meaning_key;
    if (id == "mass_nonnegative" || id == "endpoint_low" || id == "endpoint_high") {
        return true;
    }
    for (const int property : group.companion_property_indices) {
        if (id == layout.companion_properties().at(static_cast<std::size_t>(property))
                      .meaning_key + ".nonnegative") {
            return true;
        }
    }
    return false;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real
clip_to_unit (const Real value) noexcept
{
    return amrex::max(Real(0.0), amrex::min(Real(1.0), value));
}

void
make_intensive (MultiFab& intensive,
                 const MultiFab& state,
                 const MultiFab& conserved,
                 const amrex::Periodicity& periodicity,
                 const char* what)
{
    AMREX_ALWAYS_ASSERT(intensive.nComp() == state.nComp());
    AMREX_ALWAYS_ASSERT(conserved.nComp() > ConsDensity_comp);
    AMREX_ALWAYS_ASSERT(atmsim_ancillary::SameBoxLayout(intensive, state));
    AMREX_ALWAYS_ASSERT(atmsim_ancillary::SameBoxLayout(intensive, conserved));
    std::string diagnostic;
    if (!atmsim_ancillary::CheckPositiveFiniteComponent(conserved, ConsDensity_comp,
                                                        diagnostic)) {
        amrex::Abort(std::string("SBM ") + what + " density: " + diagnostic);
    }
    for (amrex::MFIter mfi(intensive, amrex::TilingIfNotGPU()); mfi.isValid();
         ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto u = state.const_array(mfi);
        const auto rho = conserved.const_array(mfi);
        const auto out = intensive.array(mfi);
        const int ncomp = state.nComp();
        amrex::ParallelFor(
            bx, ncomp,
            [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                out(i, j, k, n) = u(i, j, k, n) / rho(i, j, k, ConsDensity_comp);
            });
    }
    intensive.FillBoundary(periodicity);
    if (!intensive.is_finite(0, intensive.nComp(), 0)) {
        amrex::Abort(std::string("SBM ") + what +
                     " intensive state is nonfinite");
    }
}

void
fill_outer_halo (MultiFab& field,
                      const amrex::Geometry& geometry,
                      const SBMDomainFaceConfig& boundaries,
                      const Real* prescribed_device)
{
    const amrex::Box& domain = geometry.Domain();
    const int ncomp = field.nComp();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (geometry.isPeriodic(dir)) continue;
        for (const auto side : {amrex::Orientation::low, amrex::Orientation::high}) {
            const int face = amrex::Orientation(dir, side);
            const bool low = side == amrex::Orientation::low;
            const Real* face_prescribed_inflow =
                prescribed_device != nullptr &&
                boundaries.kind[static_cast<std::size_t>(face)] ==
                    AdvectionFaceCondition::ImposedInflow
                    ? prescribed_device + face * ncomp : nullptr;
            const int edge = low ? domain.smallEnd(dir) : domain.bigEnd(dir);
            for (amrex::MFIter mfi(field, false); mfi.isValid(); ++mfi) {
                amrex::Box ghost = mfi.fabbox();
                if (low) {
                    ghost.setBig(dir, edge - 1);
                } else {
                    ghost.setSmall(dir, edge + 1);
                }
                if (!ghost.ok()) continue;
                const auto values = field.array(mfi);
                amrex::ParallelFor(
                    ghost, ncomp,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                        if (face_prescribed_inflow != nullptr) {
                            values(i, j, k, n) = face_prescribed_inflow[n];
                            return;
                        }
                        amrex::IntVect source(AMREX_D_DECL(i, j, k));
                        source[dir] = edge;
                        values(i, j, k, n) = values(source, n);
                    });
            }
        }
    }
}

void
zero_outside_domain (MultiFab& mask, const int component,
                               const amrex::Geometry& geometry)
{
    const amrex::Box& domain = geometry.Domain();
    for (amrex::MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
        const auto values = mask.array(mfi);
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            if (geometry.isPeriodic(dir)) continue;
            amrex::Box below = mfi.fabbox();
            below.setBig(dir, domain.smallEnd(dir) - 1);
            amrex::Box above = mfi.fabbox();
            above.setSmall(dir, domain.bigEnd(dir) + 1);
            for (const amrex::Box& ghost : {below, above}) {
                if (!ghost.ok()) continue;
                amrex::ParallelFor(
                    ghost, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        values(i, j, k, component) = Real(0.0);
                    });
            }
        }
    }
}

void
apply_outer_donor_band (atmsim_ancillary::FaceFluxRate& high,
                           const atmsim_ancillary::FaceFluxRate& low,
                           const amrex::Geometry& geometry)
{
    const amrex::Box& domain = geometry.Domain();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (geometry.isPeriodic(dir)) continue;
        auto& hi_view = high.dir(dir);
        const auto& lo_view = low.dir(dir);
        const int ncomp = hi_view.nComp();
        const std::array<std::pair<int, int>, 2> temp_zones{
            {{domain.smallEnd(dir), domain.smallEnd(dir) + 1},
             {domain.bigEnd(dir), domain.bigEnd(dir) + 1}}};
        for (amrex::MFIter mfi(hi_view, false); mfi.isValid(); ++mfi) {
            const auto hi_values = hi_view.array(mfi);
            const auto lo_values = lo_view.const_array(mfi);
            for (const auto& band : temp_zones) {
                amrex::Box faces = mfi.validbox();
                faces.setSmall(dir, std::max(faces.smallEnd(dir), band.first));
                faces.setBig(dir, std::min(faces.bigEnd(dir), band.second));
                if (!faces.ok()) continue;
                amrex::ParallelFor(
                    faces, ncomp,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                        hi_values(i, j, k, n) = lo_values(i, j, k, n);
                    });
            }
        }
    }
}

amrex::Box
outer_face_slab (const amrex::Box& face_region, const amrex::Box& domain,
                    const int dir, const bool low)
{
    amrex::Box slab = face_region;
    const int boundary_plane_index = low ? domain.smallEnd(dir) : domain.bigEnd(dir) + 1;
    slab.setSmall(dir, std::max(slab.smallEnd(dir), boundary_plane_index));
    slab.setBig(dir, std::min(slab.bigEnd(dir), boundary_plane_index));
    return slab;
}

void
add_narrow_stencil_mixing (atmsim_ancillary::FaceFluxRate& low,
                      atmsim_ancillary::FaceFluxRate& scratch,
                      const atmsim_ancillary::FaceConductanceField& face_transfer_coef,
                      const amrex::Geometry& geometry,
                      const MultiFab& origin_intensive,
                      const std::vector<int>& components)
{
    std::string diagnostic;
    if (!atmsim_ancillary::MakeLowOrderDiffusionRate(scratch, face_transfer_coef, geometry,
                                                   origin_intensive, components, diagnostic)) {
        amrex::Abort("SBM low-order particle mixing: " + diagnostic);
    }
    const int ncomp = static_cast<int>(components.size());
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        MultiFab::Add(low.dir(dir), scratch.dir(dir), 0, 0, ncomp, 0);
    }
}

void
add_wide_stencil_mixing (atmsim_ancillary::FaceFluxRate& high,
                       atmsim_ancillary::FaceFluxRate& scratch,
                       const ParticleExchangeConfig& config,
                       const SBMMixingOperands& inputs,
                       const amrex::BCRec* bc,
                       const atmsim_ancillary::DiffusionBoundarySpec& boundary,
                       const amrex::Geometry& geometry,
                       const MultiFab& input_specific,
                       const MultiFab& input_density,
                       const std::vector<int>& components)
{
    atmsim_ancillary::DiffusionCoefficientSet coefficients;
    std::string diagnostic;
    if (!particle_exchange_coefficients(config, coefficients, diagnostic)) {
        amrex::Abort("SBM high-order particle mixing: " + diagnostic);
    }
    const auto& metrics = inputs.metrics;
    const bool stretched = metrics.mesh == atmsim_ancillary::DiffusionGrid::GradedSpacing;
    const amrex::Box& domain = geometry.Domain();
    const auto inv_cell_size = geometry.InvCellSizeArray();
    const int ncomp = static_cast<int>(components.size());
    const auto& h = coefficients.horizontal;
    const auto& v = coefficients.vertical;
    const bool single_pass = h.base_diffusivity == v.base_diffusivity &&
                          h.eddy_horiz_index == v.eddy_horiz_index &&
                          h.eddy_vertical_comp == v.eddy_vertical_comp;
    struct Pass {
        ScalarDiffusionDiffusivities coefficients;
        std::array<bool, AMREX_SPACEDIM> keep;
    };
    std::vector<Pass> passes;
    if (single_pass) {
        passes.push_back({h, {true, true, true}});
    } else {
        passes.push_back({v, {false, false, true}});
        passes.push_back({h, {true, true, false}});
    }
    for (const auto& pass : passes) {
        ScalarDiffusionFluxOptions policy;
        policy.coefficients = pass.coefficients;
        policy.coefficient_switches = coefficients.mode;
        for (amrex::MFIter mfi(input_specific, false); mfi.isValid(); ++mfi) {
            const amrex::Box bx = mfi.validbox();
            const auto xflux = scratch.dir(0).array(mfi);
            const auto yflux = scratch.dir(1).array(mfi);
            const auto zflux = scratch.dir(2).array(mfi);
            const auto mapfac_ux = metrics.mapfac_ux->const_array(mfi);
            const auto mf_u_yface = metrics.mf_u_yface->const_array(mfi);
            const auto mf_v_xface = metrics.mf_v_xface->const_array(mfi);
            const auto mapfac_vy = metrics.mapfac_vy->const_array(mfi);
            const auto mf_scale_x = metrics.mf_scale_x->const_array(mfi);
            const auto mf_scale_y = metrics.mf_scale_y->const_array(mfi);
            for (int local = 0; local < ncomp; ++local) {
                ScalarDiffusionStateViews field;
                field.scalar = input_specific.const_array(mfi);
                field.advected_comp = components[static_cast<std::size_t>(local)];
                field.density = input_density.const_array(mfi);
                field.density_comp = ConsDensity_comp;
                field.visc_turb = inputs.turbulent_diffusivity != nullptr
                                    ? inputs.turbulent_diffusivity->const_array(mfi)
                                    : amrex::Array4<const Real>{};
                field.xflux = xflux;
                field.yflux = yflux;
                field.zflux = zflux;
                field.flux_evaluator = local;
                if (stretched) {
                    ComputeScalarFaceFluxes_S(
                        bx, domain, field, policy, inv_cell_size[0], inv_cell_size[1],
                        metrics.stretch_dz_ptr, domain.smallEnd(2), domain.bigEnd(2),
                        amrex::Array4<const Real>{}, amrex::Array4<const Real>{},
                        mapfac_ux, mf_u_yface, mf_v_xface, mapfac_vy, bc, 0);
                    ComputeScalarDiffusionMappedTransfers_S(
                        bx, xflux, local, yflux, local, zflux, local,
                        xflux, local, yflux, local, zflux, local,
                        metrics.ax->const_array(mfi), metrics.ay->const_array(mfi),
                        mf_scale_x, mf_scale_y);
                } else {
                    ComputeScalarFaceFluxes_N(
                        bx, domain, field, policy, inv_cell_size,
                        amrex::Array4<const Real>{}, amrex::Array4<const Real>{},
                        mapfac_ux, mf_u_yface, mf_v_xface, mapfac_vy, bc, 0);
                    ComputeScalarDiffusionMappedTransfers_N(
                        bx, xflux, local, yflux, local, zflux, local,
                        xflux, local, yflux, local, zflux, local, mf_scale_x, mf_scale_y);
                }
            }
        }
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            if (!pass.keep[static_cast<std::size_t>(dir)]) { continue; }
            const int lo = domain.smallEnd(dir);
            const int hi = domain.bigEnd(dir);
            const bool periodic = geometry.isPeriodic(dir);
            const auto boundary_type_lo = boundary.kind[static_cast<std::size_t>(dir)];
            const auto boundary_type_hi = boundary.kind[static_cast<std::size_t>(dir + AMREX_SPACEDIM)];
            const MultiFab* driver_field = boundary.carrier_fields[static_cast<std::size_t>(dir)];
            for (amrex::MFIter mfi(high.dir(dir), amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const amrex::Box bx = mfi.tilebox();
                const auto out = high.dir(dir).array(mfi);
                const auto add = scratch.dir(dir).const_array(mfi);
                const auto carrier_fields = driver_field != nullptr ? driver_field->const_array(mfi)
                                                              : amrex::Array4<const Real>{};
                amrex::ParallelFor(bx, ncomp,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                        const int index = dir == 0 ? i : (dir == 1 ? j : k);
                        const bool open =
                            periodic || (index != lo && index != hi + 1) ||
                            atmsim_ancillary::DomainFaceAllowsFlux(index == lo, boundary_type_lo,
                                                                     boundary_type_hi, carrier_fields, i, j, k);
                        if (open) {
                            out(i, j, k, n) += add(i, j, k, n);
                        }
                    });
            }
            if (!high.dir(dir).is_finite(0, ncomp, 0)) {
                amrex::Abort("SBM high-order particle mixing produced a nonfinite "
                             "rate; check the stage-input density and eddy soil_vapor_diffusivity");
            }
        }
    }
}

int
extend_wall_halo (MultiFab& scalar, const int ncomp, const MultiFab& z_cc_field,
                    const amrex::Geometry& geometry)
{
    const amrex::Box& domain = geometry.Domain();
    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<int> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (amrex::MFIter mfi(scalar, false); mfi.isValid(); ++mfi) {
        amrex::Box columns = mfi.fabbox();
        for (int dir = 0; dir < 2; ++dir) {
            if (geometry.isPeriodic(dir)) {
                continue;
            }
            columns.setSmall(dir, std::max(columns.smallEnd(dir), domain.smallEnd(dir)));
            columns.setBig(dir, std::min(columns.bigEnd(dir), domain.bigEnd(dir)));
        }
        const auto q = scalar.array(mfi);
        const auto z = z_cc_field.const_array(mfi);
        for (const bool low : {true, false}) {
            const int ghost = low ? domain.smallEnd(2) - 1 : domain.bigEnd(2) + 1;
            if (ghost < columns.smallEnd(2) || ghost > columns.bigEnd(2)) {
                continue;
            }
            const int step = low ? 1 : -1;
            const int k0 = ghost + step;
            const int k1 = k0 + step;
            const int k2 = k1 + step;
            amrex::Box layer = columns;
            layer.setRange(2, ghost, 1);
            reduce_op.eval(layer, reduce_data,
                [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept -> ReduceTuple {
                    const Real zg = z(i, j, ghost);
                    const Real z0 = z(i, j, k0);
                    const Real z1 = z(i, j, k1);
                    const Real z2 = z(i, j, k2);
                    const Real sign = Real(step);
                    const Real g0 = sign * (z0 - zg);
                    const Real g1 = sign * (z1 - z0);
                    const Real g2 = sign * (z2 - z1);
                    const Real spacing_min = amrex::min(g0, amrex::min(g1, g2));
                    const Real spacing_max = amrex::max(g0, amrex::max(g1, g2));
                    if (!(amrex::Math::isfinite(zg) && amrex::Math::isfinite(z2) &&
                          spacing_min > Real(0.0) && amrex::Math::isfinite(spacing_max) &&
                          spacing_max <= Real(4.0) * spacing_min)) {
                        return {1};
                    }
                    const Real w0 = (zg - z1) * (zg - z2) / ((z0 - z1) * (z0 - z2));
                    const Real w1 = (zg - z0) * (zg - z2) / ((z1 - z0) * (z1 - z2));
                    const Real w2 = (zg - z0) * (zg - z1) / ((z2 - z0) * (z2 - z1));
                    for (int n = 0; n < ncomp; ++n) {
                        q(i, j, ghost, n) =
                            w0 * q(i, j, k0, n) + w1 * q(i, j, k1, n) + w2 * q(i, j, k2, n);
                    }
                    return {0};
                });
        }
    }
    int count = amrex::get<0>(reduce_data.value(reduce_op));
    amrex::ParallelAllReduce::Sum(count, amrex::ParallelContext::CommunicatorSub());
    return count;
}

void
fill_side_gate_mask (MultiFab& mask, const int dir,
                     const atmsim_ancillary::DiffusionBoundarySpec& boundary,
                     const amrex::Geometry& geometry)
{
    const amrex::Box& domain = geometry.Domain();
    const int lo = domain.smallEnd(dir);
    const int hi = domain.bigEnd(dir);
    const auto boundary_type_lo = boundary.kind[static_cast<std::size_t>(dir)];
    const auto boundary_type_hi = boundary.kind[static_cast<std::size_t>(dir + AMREX_SPACEDIM)];
    const MultiFab* driver_field = boundary.carrier_fields[static_cast<std::size_t>(dir)];
    mask.setVal(Real(0.0), 0, 1, mask.nGrowVect());
    for (amrex::MFIter mfi(mask, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto out = mask.array(mfi);
        const auto carrier_fields = driver_field != nullptr ? driver_field->const_array(mfi)
                                                      : Array4<const Real>{};
        amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const int index = dir == 0 ? i : j;
            if (index != lo && index != hi + 1) {
                return;
            }
            out(i, j, k, 0) = atmsim_ancillary::DomainFaceAllowsFlux(
                                  index == lo, boundary_type_lo, boundary_type_hi, carrier_fields, i, j, k)
                                  ? Real(1.0) : Real(0.0);
        });
    }
    mask.FillBoundary(geometry.periodicity());
}

void
make_grid_wide_mixing (atmsim_ancillary::FaceFluxRate& diffusive,
                                 MultiFab& scalar,
                                 std::array<MultiFab, AMREX_SPACEDIM>& raw,
                                 const std::array<MultiFab, 2>& side_gate,
                                 const ParticleExchangeConfig& config,
                                 const SBMMixingOperands& inputs,
                                 const amrex::BCRec* bc,
                                 const amrex::Geometry& geometry,
                                 const MultiFab& input_specific,
                                 const MultiFab& input_density,
                                 const std::vector<int>& components)
{
    atmsim_ancillary::DiffusionCoefficientSet coefficients;
    std::string diagnostic;
    if (!particle_exchange_coefficients(config, coefficients, diagnostic)) {
        amrex::Abort("SBM terrain particle mixing: " + diagnostic);
    }
    const auto& metrics = inputs.metrics;
    const amrex::Box& domain = geometry.Domain();
    const auto inv_cell_size = geometry.InvCellSizeArray();
    const int ncomp = static_cast<int>(components.size());
    for (int local = 0; local < ncomp; ++local) {
        MultiFab::Copy(scalar, input_specific, components[static_cast<std::size_t>(local)],
                       local, 1, 2);
    }
    const int invalid_columns = extend_wall_halo(scalar, ncomp, *inputs.z_cc_field, geometry);
    if (invalid_columns != 0) {
        amrex::Abort("SBM terrain particle mixing cannot extend the stage input past a wall in " +
                     std::to_string(invalid_columns) + " columns: the three cell-center heights "
                     "nearest each wall must be finite, increase away from it, and have gaps "
                     "within a factor of 4 of the ghost cell's");
    }
    ScalarDiffusionFluxOptions policy;
    policy.coefficients = coefficients.horizontal;
    policy.coefficient_switches = coefficients.mode;
    for (amrex::MFIter mfi(scalar, false); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.validbox();
        const auto q = scalar.const_array(mfi);
        const auto rho = input_density.const_array(mfi);
        const auto mu = inputs.turbulent_diffusivity != nullptr
                            ? inputs.turbulent_diffusivity->const_array(mfi)
                            : Array4<const Real>{};
        const auto z_node_heights = metrics.z_node_heights->const_array(mfi);
        const auto z_cc_field = inputs.z_cc_field->const_array(mfi);
        const auto mapfac_ux = metrics.mapfac_ux->const_array(mfi);
        const auto mapfac_vy = metrics.mapfac_vy->const_array(mfi);
        for (int local = 0; local < ncomp; ++local) {
            ScalarDiffusionStateViews field;
            field.scalar = q;
            field.advected_comp = local;
            field.density = rho;
            field.density_comp = ConsDensity_comp;
            field.visc_turb = mu;
            field.xflux = raw[0].array(mfi);
            field.yflux = raw[1].array(mfi);
            field.zflux = raw[2].array(mfi);
            field.flux_evaluator = local;
            ComputeScalarFaceFluxes_T(bx, domain, field, policy, coefficients.vertical,
                                         false, z_node_heights, z_cc_field, inv_cell_size, Array4<const Real>{},
                                         Array4<const Real>{}, mapfac_ux, mapfac_vy, bc, 0);
        }
        for (int dir = 0; dir < 2; ++dir) {
            if (geometry.isPeriodic(dir)) {
                continue;
            }
            const auto out = raw[static_cast<std::size_t>(dir)].array(mfi);
            const auto open = side_gate[static_cast<std::size_t>(dir)].const_array(mfi);
            const int lo = domain.smallEnd(dir);
            const int hi = domain.bigEnd(dir);
            for (const int face : {lo, hi + 1}) {
                amrex::Box faces = raw[static_cast<std::size_t>(dir)][mfi].box();
                if (face < faces.smallEnd(dir) || face > faces.bigEnd(dir)) {
                    continue;
                }
                faces.setRange(dir, face, 1);
                faces.setSmall(2, std::max(faces.smallEnd(2), domain.smallEnd(2)));
                faces.setBig(2, std::min(faces.bigEnd(2), domain.bigEnd(2)));
                amrex::ParallelFor(faces, ncomp,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                        if (open(i, j, k, 0) == Real(0.0)) { out(i, j, k, n) = Real(0.0); }
                    });
            }
        }
        for (int local = 0; local < ncomp; ++local) {
            ComputeScalarDiffusionMappedTransfers_T(
                bx, domain, raw[0].const_array(mfi), raw[1].const_array(mfi),
                raw[2].const_array(mfi), local, diffusive.dir(0).array(mfi), local,
                diffusive.dir(1).array(mfi), local, diffusive.dir(2).array(mfi), local,
                z_node_heights, metrics.ax->const_array(mfi), metrics.ay->const_array(mfi), inv_cell_size,
                metrics.mf_scale_x->const_array(mfi), metrics.mf_u_yface->const_array(mfi),
                metrics.mf_scale_y->const_array(mfi), metrics.mf_v_xface->const_array(mfi),
                true, true);
        }
    }
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (!diffusive.dir(dir).is_finite(0, ncomp, 0)) {
            amrex::Abort("SBM terrain particle mixing produced a nonfinite high-order rate; "
                         "check the stage-input density, eddy soil_vapor_diffusivity and terrain metrics");
        }
    }
}

Real
shared_copy_drift (const MultiFab& field, const amrex::Periodicity& period)
{
    MultiFab synced(field.boxArray(), field.DistributionMap(), field.nComp(), 0);
    MultiFab::Copy(synced, field, 0, 0, field.nComp(), 0);
    synced.OverrideSync(period);
    MultiFab::Subtract(synced, field, 0, 0, field.nComp(), 0);
    return synced.norm0(0, field.nComp(), amrex::IntVect(0));
}

std::string
shared_metric_drift (const atmsim_ancillary::DiffusionMetricFields& metrics,
                        const amrex::Geometry& geometry)
{
    const amrex::Box& domain = geometry.Domain();
    const amrex::Periodicity lateral(amrex::IntVect(
        AMREX_D_DECL(geometry.isPeriodic(0) ? domain.length(0) : 0,
                     geometry.isPeriodic(1) ? domain.length(1) : 0, 0)));
    const auto inv_cell_size = geometry.InvCellSizeArray();
    std::array<MultiFab, 2> slope;
    for (int dir = 0; dir < 2; ++dir) {
        const MultiFab& area = dir == 0 ? *metrics.ax : *metrics.ay;
        slope[static_cast<std::size_t>(dir)].define(area.boxArray(), area.DistributionMap(), 2, 0);
        for (amrex::MFIter mfi(area); mfi.isValid(); ++mfi) {
            const auto out = slope[static_cast<std::size_t>(dir)].array(mfi);
            const auto z_node_heights = metrics.z_node_heights->const_array(mfi);
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                out(i, j, k, 0) = dir == 0 ? Evaluate_Metric_xi_AtIface(i, j, k, inv_cell_size, z_node_heights)
                                           : Evaluate_Metric_xi_AtJface(i, j, k, inv_cell_size, z_node_heights);
                out(i, j, k, 1) = dir == 0 ? Evaluate_Metric_eta_AtIface(i, j, k, inv_cell_size, z_node_heights)
                                           : Evaluate_Metric_eta_AtJface(i, j, k, inv_cell_size, z_node_heights);
            });
        }
    }
    const std::array<std::pair<const char*, const MultiFab*>, 8> fields{{
        {"ax", metrics.ax}, {"ay", metrics.ay},
        {"the x-face terrain slopes", &slope[0]}, {"the y-face terrain slopes", &slope[1]},
        {"the u_x map factor", metrics.mapfac_ux}, {"the u_y map factor", metrics.mf_u_yface},
        {"the v_x map factor", metrics.mf_v_xface}, {"the v_y map factor", metrics.mapfac_vy}}};
    for (const auto& [name, field] : fields) {
        const Real mismatch = shared_copy_drift(*field, lateral);
        if (mismatch != Real(0.0)) {
            std::ostringstream message;
            message.precision(6);
            message << name << " differ by " << mismatch;
            return message.str();
        }
    }
    return {};
}

void
add_paired_grid_mixing (atmsim_ancillary::FaceFluxRate& low,
                            atmsim_ancillary::FaceFluxRate& high,
                            const atmsim_ancillary::FaceFluxRate& diffusive,
                            const atmsim_ancillary::FaceConductanceField& face_transfer_coef,
                            const amrex::Geometry& geometry,
                            const MultiFab& origin_intensive,
                            const int* chunk_comp_count,
                            const PairedGroup* groups,
                            const int group_total,
                            const int* members,
                            const ConstraintSlotDescriptor* coordinates,
                            const ConstraintWeight* terms,
                            const bool match)
{
    const amrex::Box& domain = geometry.Domain();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const int lo = domain.smallEnd(dir);
        const int hi = domain.bigEnd(dir);
        const bool periodic = geometry.isPeriodic(dir);
        const amrex::IntVect shift = amrex::IntVect::TheDimensionVector(dir);
        for (amrex::MFIter mfi(low.dir(dir), amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const auto lo_out = low.dir(dir).array(mfi);
            const auto hi_out = high.dir(dir).array(mfi);
            const auto d = diffusive.dir(dir).const_array(mfi);
            const auto t = face_transfer_coef.dir(dir).const_array(mfi);
            const auto z = origin_intensive.const_array(mfi);
            amrex::ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const amrex::IntVect cell(AMREX_D_DECL(i, j, k));
                const amrex::IntVect left = cell - shift;
                const Real tf = t(i, j, k, 0);
                const bool exchange = periodic || (cell[dir] != lo && cell[dir] != hi + 1) ||
                                      tf != Real(0.0);
                for (int g = 0; g < group_total; ++g) {
                    const PairedGroup group = groups[g];
                    Real pottemp = Real(1.0);
                    if (match && exchange) {
                        bool finite = true;
                        for (int c = 0; c < group.form_count; ++c) {
                            const auto& form = coordinates[group.form_begin_index + c];
                            Real nominal_flux = Real(0.0);
                            Real native_flux = Real(0.0);
                            for (int s = 0; s < form.weight_count; ++s) {
                                const auto& term = terms[form.weight_start + s];
                                const int global = chunk_comp_count[term.component];
                                const Real nominal = -tf * (z(cell, global) - z(left, global));
                                nominal_flux = std::fma(term.coefficient, nominal, nominal_flux);
                                native_flux = std::fma(term.coefficient,
                                                       d(i, j, k, term.component), native_flux);
                            }
                            const Real fraction =
                                diffusion_rate_ratio(native_flux, nominal_flux);
                            if (amrex::Math::isnan(fraction)) { finite = false; }
                            pottemp = amrex::min(pottemp, fraction);
                        }
                        if (!finite) { pottemp = std::numeric_limits<Real>::quiet_NaN(); }
                    }
                    for (int m = 0; m < group.member_count; ++m) {
                        const int local = members[group.member_begin_index + m];
                        const int global = chunk_comp_count[local];
                        const Real nominal = exchange
                            ? -tf * (z(cell, global) - z(left, global)) : Real(0.0);
                        lo_out(i, j, k, local) += pottemp * nominal;
                        hi_out(i, j, k, local) += d(i, j, k, local);
                    }
                }
            });
        }
        if (!low.dir(dir).is_finite(0, low.nComp(), 0)) {
            amrex::Abort("SBM terrain particle mixing produced a nonfinite low-order rate; "
                         "check the limiter-trial base, including the ghost cells read "
                         "across periodic and open faces");
        }
    }
}

void
fill_gate_ratio_halo (MultiFab& ratios, const amrex::Geometry& geometry,
                        const SBMDomainFaceConfig& boundaries)
{
    const amrex::Box& domain = geometry.Domain();
    const int ncomp = ratios.nComp();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (geometry.isPeriodic(dir)) continue;
        for (const auto side : {amrex::Orientation::low, amrex::Orientation::high}) {
            const int face = amrex::Orientation(dir, side);
            if (boundaries.diffusion[static_cast<std::size_t>(face)] ==
                atmsim_ancillary::FaceBoundaryType::Closed) {
                continue;
            }
            const bool low = side == amrex::Orientation::low;
            for (amrex::MFIter mfi(ratios, false); mfi.isValid(); ++mfi) {
                amrex::Box ghost = mfi.fabbox();
                if (low) {
                    ghost.setBig(dir, domain.smallEnd(dir) - 1);
                } else {
                    ghost.setSmall(dir, domain.bigEnd(dir) + 1);
                }
                if (!ghost.ok()) continue;
                const auto values = ratios.array(mfi);
                amrex::ParallelFor(ghost, ncomp,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                        values(i, j, k, n) = Real(1.0);
                    });
            }
        }
    }
}

void
check_outer_face_drivers (const std::array<const MultiFab*, AMREX_SPACEDIM>& carrier_fields,
                              const amrex::Geometry& geometry,
                              const SBMDomainFaceConfig& boundaries,
                              const int level,
                              const int stage)
{
    const amrex::Box& domain = geometry.Domain();
    std::array<int, domain_face_count> violation{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (geometry.isPeriodic(dir)) continue;
        for (const auto side : {amrex::Orientation::low, amrex::Orientation::high}) {
            const int face = amrex::Orientation(dir, side);
            const bool low = side == amrex::Orientation::low;
            const AdvectionFaceCondition kind = boundaries.kind[static_cast<std::size_t>(face)];
            const Real outward_factor = low ? Real(-1.0) : Real(1.0);
            amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
            amrex::ReduceData<int> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;
            for (amrex::MFIter mfi(*carrier_fields[static_cast<std::size_t>(dir)], false);
                 mfi.isValid(); ++mfi) {
                const amrex::Box slab =
                    outer_face_slab(mfi.validbox(), domain, dir, low);
                if (!slab.ok()) continue;
                const auto flux = carrier_fields[static_cast<std::size_t>(dir)]->const_array(mfi);
                reduce_op.eval(slab, reduce_data,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple {
                        const Real outward = outward_factor * flux(i, j, k, 0);
                        if (kind == AdvectionFaceCondition::SolidWall) {
                            return {outward != Real(0.0) ? 1 : 0};
                        }
                        AdvectionFaceContext input;
                        input.kind = kind;
                        input.egress_carrier = outward;
                        input.supplied_spectral_state_present = true;
                        input.supplied_spectral_group_complete = true;
                        return {resolve_advection_face(input).accepted() ? 0 : 2};
                    });
            }
            violation[static_cast<std::size_t>(face)] =
                std::max(0, amrex::get<0>(reduce_data.value(reduce_op)));
        }
    }
    amrex::ParallelAllReduce::Max(violation.data(), domain_face_count,
                                  amrex::ParallelContext::CommunicatorSub());
    for (int face = 0; face < domain_face_count; ++face) {
        const int code = violation[static_cast<std::size_t>(face)];
        if (code == 0) continue;
        std::ostringstream message;
        message << (code == 1 ? "SBM impermeable wall " : "SBM advective outflow ")
                << face_label(face)
                << (code == 1 ? " has a nonzero dry-air carrier_fields"
                              : " received an inward dry-air carrier_fields")
                << " (level=" << level << ", stage=" << stage << ')';
        amrex::Abort(message.str());
    }
}

void
tally_boundary_flux (const atmsim_ancillary::FaceFluxRate& accepted,
                           const int* components,
                           const int component_total,
                           const amrex::Geometry& geometry,
                           const MultiFab* covered,
                           const int ncomp,
                           double* partial,
                           double& face_point_count)
{
    const amrex::Box& domain = geometry.Domain();
    const auto cell_size = geometry.CellSizeArray();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (geometry.isPeriodic(dir)) continue;
        const auto& flux_dir = accepted.dir(dir);
        Real area = Real(1.0);
        for (int other = 0; other < AMREX_SPACEDIM; ++other) {
            if (other != dir) area *= cell_size[other];
        }
        for (const auto side : {amrex::Orientation::low, amrex::Orientation::high}) {
            const int face = amrex::Orientation(dir, side);
            const bool low = side == amrex::Orientation::low;
            const Real outward_factor = low ? Real(-1.0) : Real(1.0);
            const int edge_cell_index = low ? domain.smallEnd(dir) : domain.bigEnd(dir);
            for (amrex::MFIter mfi(flux_dir, false); mfi.isValid(); ++mfi) {
                const amrex::Box slab =
                    outer_face_slab(mfi.validbox(), domain, dir, low);
                if (!slab.ok()) continue;
                face_point_count += static_cast<double>(slab.numPts());
                const auto rate = flux_dir.const_array(mfi);
                const bool masked = covered != nullptr;
                const auto mask = masked ? covered->const_array(mfi)
                                         : Array4<const Real>{};
                double* face_plane = partial +
                    static_cast<std::ptrdiff_t>(mfi.LocalIndex() * domain_face_count + face) *
                    2 * ncomp;
                amrex::ParallelFor(component_total,
                    [=] AMREX_GPU_DEVICE(int n) noexcept {
                        double outward = 0.0;
                        double magnitude_flux_sum = 0.0;
                        amrex::Loop(slab, [&] (int i, int j, int k) noexcept {
                            Real open = Real(1.0);
                            if (masked) {
                                amrex::IntVect cell(AMREX_D_DECL(i, j, k));
                                cell[dir] = edge_cell_index;
                                open = Real(1.0) - mask(cell, 0);
                            }
                            const Real transfer =
                                outward_factor * area * rate(i, j, k, n) * open;
                            outward += static_cast<double>(transfer);
                            magnitude_flux_sum += static_cast<double>(amrex::Math::abs(transfer));
                        });
                        face_plane[2 * components[n]] = outward;
                        face_plane[2 * components[n] + 1] = magnitude_flux_sum;
                    });
            }
        }
    }
}

bool
coarse_blend_weight (const double target_clock,
                    const double coarse_old_instant,
                    const double coarse_new_instant,
                    const double dt_min,
                    double& pottemp,
                    std::string& diagnostic)
{
    diagnostic.clear();
    pottemp = 0.0;
    if (!std::isfinite(target_clock) ||
        !std::isfinite(coarse_old_instant) ||
        !std::isfinite(coarse_new_instant) ||
        !std::isfinite(dt_min) || !(dt_min > 0.0) ||
        !(coarse_new_instant > coarse_old_instant)) {
        diagnostic = "coarse SBM stage bracket has invalid times or timestep";
        return false;
    }
    if (sem_time_match(target_clock, coarse_old_instant, dt_min)) {
        pottemp = 0.0;
        return true;
    }
    if (sem_time_match(target_clock, coarse_new_instant, dt_min)) {
        pottemp = 1.0;
        return true;
    }
    if (!(target_clock > coarse_old_instant &&
          target_clock < coarse_new_instant)) {
        diagnostic = "fine SBM stage time is outside the accepted coarse bracket";
        return false;
    }
    pottemp = (target_clock - coarse_old_instant) /
            (coarse_new_instant - coarse_old_instant);
    if (!std::isfinite(pottemp) || !(pottemp > 0.0 && pottemp < 1.0)) {
        diagnostic = "fine SBM stage interpolation fraction is invalid";
        return false;
    }
    return true;
}

bool
coarse_scratch_ends_ok (const MultiFab& parent_stage,
                              const int component_total,
                              const int new_slot_base,
                              const int density_old_slot,
                              const amrex::Box& coarse_fill_region)
{
    amrex::ReduceOps<amrex::ReduceOpMin> reduce_op;
    amrex::ReduceData<int> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (amrex::MFIter mfi(parent_stage, false); mfi.isValid(); ++mfi) {
        const amrex::Box staged = mfi.fabbox() & coarse_fill_region;
        if (!staged.ok()) continue;
        const auto values = parent_stage.const_array(mfi);
        reduce_op.eval(staged, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple {
                const Real rho_old = values(i, j, k, density_old_slot);
                const Real advanced_density = values(i, j, k, density_old_slot + 1);
                bool ok = amrex::Math::isfinite(rho_old) &&
                          amrex::Math::isfinite(advanced_density) &&
                          rho_old > Real(0.0) && advanced_density > Real(0.0);
                for (int n = 0; n < component_total && ok; ++n) {
                    ok = amrex::Math::isfinite(values(i, j, k, n)) &&
                         amrex::Math::isfinite(values(i, j, k, new_slot_base + n));
                }
                return {ok ? 1 : 0};
            });
    }
    int all_valid = amrex::get<0>(reduce_data.value(reduce_op));
    amrex::ParallelDescriptor::ReduceIntMin(all_valid);
    return all_valid != 0;
}

void
fill_coarse_parent_halo (MultiFab& destination,
                           MultiFab& missing_fine_halo,
                           const MultiFab& coarse_bin_prev,
                           const MultiFab& coarse_bin_next,
                           const MultiFab& fine_source_bins,
                           const MultiFab& fine_source_totals,
                           const SBMAMRCoarseSnapshot& parent,
                           const amrex::Geometry& fine_grid,
                           const std::vector<ConstraintClosureBatch>& chunks,
                           const int widest_chunk_span,
                           const double target_clock,
                           const double coarse_old_state_instant,
                           const double coarse_new_state_instant,
                           const int level,
                           const int stage,
                           const char* role,
                           MultiFab& parent_pack,
                           MultiFab& parent_stage,
                           const SBMAMRGhostSampler* probe = nullptr,
                           std::array<bool, 2>* split_checked_flags = nullptr)
{
    using SteadyTimer = std::chrono::steady_clock;
    const bool timed_coarse_fill = parent.timed_coarse_fill;
    const auto fill_begin_tick = timed_coarse_fill ? SteadyTimer::now()
                                                : SteadyTimer::time_point{};
    double parallel_copy_time = 0.0;
    int parallel_copy_count = 0;
    const int active_phase = std::strcmp(role, "input") == 0 ? 0
        : (std::strcmp(role, "limiter-base") == 0 ? 1 : 2);
    const bool watch_role_active = probe == nullptr ||
        probe->target_role == active_phase;
    bool inject_local_store_fault = false;
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    inject_local_store_fault =
        parent.inject_coarse_store_fault && level == 1 && stage == 0 &&
        active_phase == 0 && amrex::ParallelDescriptor::MyProc() == 0;
#endif
    const double coarse_step_len = parent.new_time - parent.old_time;
    const double dt_min = std::min(parent.fine_step_interval, coarse_step_len);
    double pottemp = 0.0;
    std::string diagnostic;
    if (!coarse_blend_weight(target_clock, parent.old_time, parent.new_time,
                            dt_min, pottemp, diagnostic)) {
        amrex::Abort("SBM coarse/fine stage interpolation: " + diagnostic);
    }
    if (!sem_time_match(coarse_old_state_instant, parent.old_time,
                               dt_min) ||
        !sem_time_match(coarse_new_state_instant, parent.new_time,
                               dt_min)) {
        amrex::Abort("SBM coarse spectrum and host density endpoints do not "
                     "share semantic times");
    }
    if (parent.coarse_cons_old == nullptr || parent.parent_state_new == nullptr ||
        !parent.refinement_ratio.allGT(0) ||
        coarse_bin_prev.nComp() != destination.nComp() ||
        coarse_bin_next.nComp() != destination.nComp() ||
        parent.coarse_cons_old->nComp() <= ConsDensity_comp ||
        parent.parent_state_new->nComp() <= ConsDensity_comp ||
        !atmsim_ancillary::SameBoxLayout(coarse_bin_prev,
                                       coarse_bin_next) ||
        !atmsim_ancillary::SameBoxLayout(coarse_bin_prev,
                                       *parent.coarse_cons_old) ||
        !atmsim_ancillary::SameBoxLayout(coarse_bin_prev,
                                       *parent.parent_state_new) ||
        !atmsim_ancillary::SameBoxLayout(destination, missing_fine_halo) ||
        missing_fine_halo.nComp() < 3 ||
        !destination.nGrowVect().allGE(amrex::IntVect(2)) ||
        !missing_fine_halo.nGrowVect().allGE(amrex::IntVect(2))) {
        amrex::Abort("SBM coarse/fine stage interpolation received an "
                     "incompatible layout");
    }

    amrex::BoxArray coarsened_grids = destination.boxArray();
    coarsened_grids.coarsen(parent.refinement_ratio);
    const amrex::IntVect coarse_halo(2);
    if (parent_stage.nComp() != 2 * widest_chunk_span + 2 ||
        parent_stage.boxArray() != coarsened_grids ||
        parent_stage.DistributionMap() != destination.DistributionMap() ||
        parent_stage.nGrowVect() != coarse_halo) {
        parent_stage.define(coarsened_grids, destination.DistributionMap(),
                            2 * widest_chunk_span + 2, coarse_halo);
    }
    parent_stage.setVal(std::numeric_limits<Real>::quiet_NaN());
    const bool per_component_coarse_fill = parent.per_component_coarse_fill;
    if (!per_component_coarse_fill) {
        if (parent_pack.nComp() != 2 * widest_chunk_span + 2 ||
            parent_pack.boxArray() != coarse_bin_prev.boxArray() ||
            parent_pack.DistributionMap() !=
                coarse_bin_prev.DistributionMap()) {
            parent_pack.define(coarse_bin_prev.boxArray(),
                               coarse_bin_prev.DistributionMap(),
                               2 * widest_chunk_span + 2, 0);
            parent_pack.setVal(std::numeric_limits<Real>::quiet_NaN());
        }
    }

    amrex::Box coarse_extent_box = fine_grid.Domain();
    coarse_extent_box.coarsen(parent.refinement_ratio);
    amrex::IntVect coarse_period_vec(0);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (fine_grid.isPeriodic(dir)) coarse_period_vec[dir] = coarse_extent_box.length(dir);
    }
    const amrex::Periodicity coarse_wrap(coarse_period_vec);
    amrex::Box coarse_fill_region = coarse_extent_box;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (fine_grid.isPeriodic(dir)) coarse_fill_region.grow(dir, coarse_halo[dir]);
    }
    const int density_old_slot = 2 * widest_chunk_span;
    const int density_new_slot = density_old_slot + 1;
    auto timed_copy = [&] (auto&& operation) {
        if (timed_coarse_fill) {
            const auto copy_begin_tick = SteadyTimer::now();
            operation();
            parallel_copy_time +=
                std::chrono::duration<double>(SteadyTimer::now() - copy_begin_tick).count();
        } else {
            operation();
        }
        ++parallel_copy_count;
    };

    missing_fine_halo.setVal(Real(0.0), 0, 3, 2);
    missing_fine_halo.setVal(Real(1.0), 0, 1, 2);
    missing_fine_halo.setVal(Real(0.0), 0, 1, 0);
    missing_fine_halo.FillBoundary(0, 1, fine_grid.periodicity());
    zero_outside_domain(missing_fine_halo, 0, fine_grid);
    amrex::IntVect injected_cell(std::numeric_limits<int>::min());
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    if (inject_local_store_fault) {
        injected_cell = sbm_qual_checks::first_coarse_only_pad(missing_fine_halo);
    }
#endif

    if (probe != nullptr && watch_role_active &&
        probe->seed_finite_sentinel) {
        const auto watch_cell = probe->fine_cell;
        const int watch_component = probe->global_comp_id;
        const Real sentinel = probe->sentinel_value;
        for (amrex::MFIter mfi(destination, false); mfi.isValid(); ++mfi) {
            const auto target = destination.array(mfi);
            const auto missing = missing_fine_halo.const_array(mfi);
            amrex::ParallelFor(
                mfi.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    if (missing(i, j, k, 0) == Real(1.0) &&
                        i == watch_cell[0] && j == watch_cell[1] &&
                        k == watch_cell[2]) {
                        target(i, j, k, watch_component) = sentinel;
                    }
                });
        }
    }

    const Real nan_fill = std::numeric_limits<Real>::quiet_NaN();
    for (amrex::MFIter mfi(destination, false); mfi.isValid(); ++mfi) {
        const amrex::Box fab_box = mfi.fabbox();
        const auto missing = missing_fine_halo.const_array(mfi);
        const auto target = destination.array(mfi);
        const int ncomp = destination.nComp();
        amrex::ParallelFor(
            fab_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (missing(i, j, k, 0) != Real(1.0)) return;
                for (int n = 0; n < ncomp; ++n) {
                    target(i, j, k, n) = nan_fill;
                }
            });
    }

    std::vector<int> linear_component_list;
    std::vector<int> block_starts;
    linear_component_list.reserve(static_cast<std::size_t>(destination.nComp()));
    block_starts.reserve(chunks.size());
    for (const auto& chunk : chunks) {
        block_starts.push_back(static_cast<int>(linear_component_list.size()));
        linear_component_list.insert(linear_component_list.end(),
                                    chunk.components.begin(),
                                    chunk.components.end());
    }
    if (linear_component_list.size() !=
        static_cast<std::size_t>(destination.nComp())) {
        amrex::Abort("SBM coarse/fine stage chunks do not cover every "
                     "spectrum component exactly once");
    }
    amrex::Gpu::DeviceVector<int> device_comp_list(linear_component_list.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, linear_component_list.begin(),
                     linear_component_list.end(), device_comp_list.begin());

    const auto coarse_old_wrap = coarse_wrap;
    for (std::size_t chunk_slot = 0; chunk_slot < chunks.size();
         ++chunk_slot) {
        const auto& chunk = chunks[chunk_slot];
        if (chunk.components.empty() ||
            static_cast<int>(chunk.components.size()) >
                widest_chunk_span) {
            amrex::Abort("SBM coarse/fine stage chunk exceeds bounded scratch");
        }
        const int component_total =
            static_cast<int>(chunk.components.size());
        if (per_component_coarse_fill) {
            for (std::size_t local = 0; local < chunk.components.size(); ++local) {
                const int global = chunk.components[local];
                timed_copy([&] {
                    parent_stage.ParallelCopy(
                        coarse_bin_prev, global, static_cast<int>(local), 1,
                        amrex::IntVect(0), coarse_halo, coarse_old_wrap);
                });
                timed_copy([&] {
                    parent_stage.ParallelCopy(
                        coarse_bin_next, global,
                        widest_chunk_span + static_cast<int>(local), 1,
                        amrex::IntVect(0), coarse_halo, coarse_old_wrap);
                });
            }
            timed_copy([&] {
                parent_stage.ParallelCopy(
                    *parent.coarse_cons_old, ConsDensity_comp, density_old_slot, 1,
                    amrex::IntVect(0), coarse_halo, coarse_old_wrap);
            });
            timed_copy([&] {
                parent_stage.ParallelCopy(
                    *parent.parent_state_new, ConsDensity_comp, density_new_slot, 1,
                    amrex::IntVect(0), coarse_halo, coarse_old_wrap);
            });
        } else {
            const int component_base = block_starts[chunk_slot];
            const int* component_source_map =
                device_comp_list.data() + component_base;
            for (amrex::MFIter mfi(parent_pack, false); mfi.isValid(); ++mfi) {
                const amrex::Box bx = mfi.validbox();
                const auto old_view = coarse_bin_prev.const_array(mfi);
                const auto new_view = coarse_bin_next.const_array(mfi);
                const auto rho_old = parent.coarse_cons_old->const_array(mfi);
                const auto advanced_density = parent.parent_state_new->const_array(mfi);
                const auto pack = parent_pack.array(mfi);
                amrex::ParallelFor(
                    bx, 2 * component_total + 2,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k,
                                         int local) noexcept {
                        if (local < component_total) {
                            const int global = component_source_map[local];
                            pack(i, j, k, local) =
                                old_view(i, j, k, global);
                        } else if (local < 2 * component_total) {
                            const int comp_slot =
                                local - component_total;
                            const int global =
                                component_source_map[comp_slot];
                            pack(i, j, k,
                                 widest_chunk_span + comp_slot) =
                                new_view(i, j, k, global);
                        } else if (local == 2 * component_total) {
                            pack(i, j, k, density_old_slot) =
                                rho_old(i, j, k, ConsDensity_comp);
                        } else {
                            pack(i, j, k, density_new_slot) =
                                advanced_density(i, j, k, ConsDensity_comp);
                        }
                    });
            }
            timed_copy([&] {
                parent_stage.ParallelCopy(
                    parent_pack, 0, 0, 2 * widest_chunk_span + 2,
                    amrex::IntVect(0), coarse_halo, coarse_old_wrap);
            });
        }

        if (!coarse_scratch_ends_ok(parent_stage, component_total,
                                          widest_chunk_span,
                                          density_old_slot, coarse_fill_region)) {
            std::ostringstream message;
            message.precision(17);
            message << "SBM coarse/fine endpoint data are not finite with "
                    << "positive density (level=" << level << ", stage="
                    << stage << ", role=" << role << ", target_clock="
                    << target_clock << ", coarse_old=" << parent.old_time
                    << ", coarse_new=" << parent.new_time << ", rank="
                    << amrex::ParallelDescriptor::MyProc() << ')';
            amrex::Abort(message.str());
        }

        const int component_base = block_starts[chunk_slot];
        const Real blend_weight_real = static_cast<Real>(pottemp);
        const auto device_comp_ptr = device_comp_list.data();
        const amrex::IntVect refinement_ratio = parent.refinement_ratio;
        const amrex::IntVect watch_cell =
            probe == nullptr ? amrex::IntVect(-1) : probe->fine_cell;
        const int skipped_index =
            probe == nullptr ? -1 : probe->bypassed_global_component;
        const bool skip_count_only =
            probe != nullptr && probe->skip_write_count_only;
        const int watch_stage = probe == nullptr ? -1 : probe->target_stage;
        const bool watch_role_ok = watch_role_active;
        for (amrex::MFIter mfi(destination, false); mfi.isValid(); ++mfi) {
            const amrex::Box fab_box = mfi.fabbox();
            const auto coarse = parent_stage.const_array(mfi);
            const auto missing = missing_fine_halo.array(mfi);
            const auto target = destination.array(mfi);
            const auto component_source_map = device_comp_ptr + component_base;
            amrex::ParallelFor(
                fab_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    if (missing(i, j, k, 0) != Real(1.0)) return;
                    amrex::IntVect cover_cell(i, j, k);
                    cover_cell.coarsen(refinement_ratio);
                    const Real rho0 = coarse(cover_cell[0], cover_cell[1],
                                             cover_cell[2], density_old_slot);
                    const Real rho1 = coarse(cover_cell[0], cover_cell[1],
                                             cover_cell[2], density_new_slot);
                    const Real rho_interp_val = (Real(1.0) - blend_weight_real) * rho0 +
                                       blend_weight_real * rho1;
                    int written_count = 0;
                    for (int local = 0; local < component_total; ++local) {
                        const int global = component_source_map[local];
                        const bool watch_fault_cell =
                            global == skipped_index &&
                            watch_role_ok &&
                            (watch_stage < 0 || watch_stage == stage) &&
                            i == watch_cell[0] && j == watch_cell[1] &&
                            k == watch_cell[2];
                        const bool skip_write =
                            watch_fault_cell && !skip_count_only;
                        const bool skip_local_write =
                            inject_local_store_fault && global == 0 &&
                            i == injected_cell[0] && j == injected_cell[1] &&
                            k == injected_cell[2];
                        const Real u0 = coarse(cover_cell[0], cover_cell[1],
                                               cover_cell[2], local);
                        const Real u1 = coarse(
                            cover_cell[0], cover_cell[1], cover_cell[2],
                            widest_chunk_span + local);
                        const Real u_t = (Real(1.0) - blend_weight_real) * u0 +
                                         blend_weight_real * u1;
                        const Real intensive = u_t / rho_interp_val;
                        const bool positive_bound_expected =
                            ((blend_weight_real < Real(1.0)) && u0 > Real(0.0)) ||
                            ((blend_weight_real > Real(0.0)) && u1 > Real(0.0));
                        const bool quot_valid =
                            amrex::Math::isfinite(rho_interp_val) && rho_interp_val > Real(0.0) &&
                            amrex::Math::isfinite(u_t) && u_t >= Real(0.0) &&
                            amrex::Math::isfinite(intensive) &&
                            intensive >= Real(0.0) &&
                            (!(positive_bound_expected) ||
                             (u_t > Real(0.0) && intensive > Real(0.0)));
                        if (!skip_write && !skip_local_write) {
                            if (quot_valid) {
                                target(i, j, k, global) = intensive;
                            } else {
                                target(i, j, k, global) =
                                    std::numeric_limits<Real>::infinity();
                                missing(i, j, k, 2) = Real(1.0);
                            }
                        }
                        if (!(watch_fault_cell && skip_count_only)) {
                            ++written_count;
                        }
                    }
                    missing(i, j, k, 1) += static_cast<Real>(written_count);
                });
        }
    }

    for (amrex::MFIter mfi(destination, false); mfi.isValid(); ++mfi) {
        const amrex::Box fab_box = mfi.fabbox();
        const auto mask = missing_fine_halo.array(mfi);
        const int ncomp = destination.nComp();
        const auto target = destination.const_array(mfi);
        const int read_component = probe == nullptr
            ? -1 : probe->global_comp_id;
        const amrex::IntVect read_cell = probe == nullptr
            ? amrex::IntVect(-1) : probe->fine_cell;
        const bool read_role_ok = watch_role_active;
        const int read_stage = probe == nullptr
            ? -1 : probe->target_stage;
        auto* read_value = probe == nullptr
            ? nullptr : probe->captured_intensive_device;
        auto* read_hit = probe == nullptr ? nullptr : probe->capture_flag_device;
        amrex::ParallelFor(
            fab_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (mask(i, j, k, 0) != Real(1.0)) return;
                int destination_bad_flag = 0;
                const bool ratio_failed =
                    mask(i, j, k, 2) == Real(1.0);
                for (int component = 0; component < ncomp; ++component) {
                    const Real value = target(i, j, k, component);
                    if (!amrex::Math::isfinite(value) || value < Real(0.0)) {
                        if (ratio_failed &&
                            value == std::numeric_limits<Real>::infinity()) {
                            continue;
                        }
                        destination_bad_flag = 1;
                        break;
                    }
                }
                if (destination_bad_flag != 0) {
                    mask(i, j, k, 2) = ratio_failed
                        ? Real(3.0) : Real(2.0);
                }
                if (read_value != nullptr && read_hit != nullptr &&
                    read_role_ok &&
                    (read_stage < 0 || read_stage == stage) &&
                    i == read_cell[0] && j == read_cell[1] &&
                    k == read_cell[2]) {
                    *read_value = target(i, j, k, read_component);
                    *read_hit = 1;
                }
            });
    }
    const Real destination_fault_code = missing_fine_halo.max(2, 2);
    if (destination_fault_code == Real(2.0) ||
        destination_fault_code == Real(3.0)) {
        std::ostringstream message;
        message.precision(17);
        message << "SBM coarse/fine stage left a coarse-only parent ghost "
                << "component unwritten or invalid in the destination"
                << (destination_fault_code == Real(3.0)
                        ? " (also found an invalid quotient)" : "")
                << " (level=" << level << ", stage=" << stage << ", role="
                << role << ", target_clock=" << target_clock
                << ", coarse_old=" << parent.old_time << ", coarse_new="
                << parent.new_time << ", rank="
                << amrex::ParallelDescriptor::MyProc()
                << (inject_local_store_fault
                        ? ", assignment_only_fault=rank-local" : "")
                << ')';
        amrex::Abort(message.str());
    }
    if (destination_fault_code == Real(1.0)) {
        std::ostringstream message;
        message.precision(17);
        message << "SBM coarse/fine stage produced an unrepresentable "
                << "U(t)/density_list_d(t) quotient (level=" << level << ", stage="
                << stage << ", role=" << role << ", target_clock="
                << target_clock << ", coarse_old=" << parent.old_time
                << ", coarse_new=" << parent.new_time << ", rank="
                << amrex::ParallelDescriptor::MyProc() << ')';
        amrex::Abort(message.str());
    }

    for (amrex::MFIter mfi(destination, false); mfi.isValid(); ++mfi) {
        const amrex::Box fab_box = mfi.fabbox();
        const auto mask = missing_fine_halo.array(mfi);
        const int ncomp = destination.nComp();
        amrex::ParallelFor(
            fab_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (mask(i, j, k, 0) == Real(1.0)) {
                    mask(i, j, k, 0) =
                        (mask(i, j, k, 1) == static_cast<Real>(ncomp))
                            ? Real(0.0) : Real(1.0);
                }
            });
    }
    if (missing_fine_halo.max(0, 2) != Real(0.0)) {
        std::ostringstream message;
        message.precision(17);
        message << "SBM coarse/fine stage omitted a required parent ghost "
                << "component write (level=" << level << ", stage=" << stage
                << ", role=" << role << ", target_clock=" << target_clock
                << ", coarse_old=" << parent.old_time << ", coarse_new="
                << parent.new_time << ", rank="
                << amrex::ParallelDescriptor::MyProc() << ')';
        amrex::Abort(message.str());
    }
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    if (split_checked_flags != nullptr &&
        parent.check_split_ghost_values && active_phase == 0) {
        const bool at_stage_start = stage == 0 &&
            sem_time_match(target_clock, parent.old_time, dt_min);
        const bool interior = pottemp > 0.0 && pottemp < 1.0;
        const std::size_t slot = at_stage_start ? 0U : 1U;
        if ((at_stage_start || interior) && !(*split_checked_flags)[slot]) {
            amrex::Gpu::streamSynchronize();
            sbm_qual_checks::audit_split_ghost_pads(
                destination, fine_source_bins, fine_source_totals,
                coarse_bin_prev, coarse_bin_next, parent, fine_grid,
                pottemp, stage, target_clock);
            (*split_checked_flags)[slot] = true;
        }
    }
#else
    amrex::ignore_unused(fine_source_bins, fine_source_totals,
                         split_checked_flags);
#endif
    amrex::Gpu::streamSynchronize();
    if (timed_coarse_fill) {
        std::uint64_t local_scratch_bytes = 0;
        std::uint64_t local_packed_bytes = 0;
        for (amrex::MFIter mfi(parent_stage, false); mfi.isValid(); ++mfi) {
            local_scratch_bytes += static_cast<std::uint64_t>(
                parent_stage[mfi].nBytesOwned());
        }
        if (parent_pack.isDefined()) {
            for (amrex::MFIter mfi(parent_pack, false);
                 mfi.isValid(); ++mfi) {
                local_packed_bytes += static_cast<std::uint64_t>(
                    parent_pack[mfi].nBytesOwned());
            }
        }
        std::cout << std::setprecision(9)
                  << "SBM_AMR_PROFILE_PARENT rank="
                  << amrex::ParallelDescriptor::MyProc()
                  << " level=" << level << " stage=" << stage
                  << " role=" << role
                  << " ncomp=" << destination.nComp()
                  << " widest_chunk_span=" << widest_chunk_span
                  << " chunks=" << chunks.size()
                  << " parent_fill_mode="
                  << (per_component_coarse_fill ? "componentwise" : "packed")
                  << " parallel_copy_count=" << parallel_copy_count
                  << " parallel_copy_wall_s=" << parallel_copy_time
                  << " parent_fill_wall_s="
                  << std::chrono::duration<double>(SteadyTimer::now() -
                                                    fill_begin_tick).count()
                  << " coarse_stage_fab_bytes_local="
                  << local_scratch_bytes
                  << " coarse_source_pack_fab_bytes_local="
                  << local_packed_bytes
                  << " rank_live_fab_bytes="
                  << amrex::TotalBytesAllocatedInFabs()
                  << std::endl;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real
face_adjust (const atmsim_sbm::ConstraintSlotDescriptor& descriptor,
                 const atmsim_sbm::ConstraintWeight* terms,
                 const DirFaceViews& low,
                 const DirFaceViews& high,
                 const int i,
                 const int j,
                 const int k,
                 const int dir,
                 const int side,
                 const Real tau,
                 const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size) noexcept
{
    const int fi = i + (dir == 0 && side > 0 ? 1 : 0);
    const int fj = j + (dir == 1 && side > 0 ? 1 : 0);
    const int fk = k + (dir == 2 && side > 0 ? 1 : 0);
    Real gradient_flux = Real(0.0);
    for (int t = 0; t < descriptor.weight_count; ++t) {
        const auto& term = terms[descriptor.weight_start + t];
        gradient_flux = std::fma(term.coefficient,
                          high[dir](fi, fj, fk, term.component) -
                              low[dir](fi, fj, fk, term.component),
                          gradient_flux);
    }
    const Real outward_factor = side > 0 ? Real(1.0) : Real(-1.0);
    return -outward_factor * tau * inv_cell_size[dir] * gradient_flux;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real
face_abs_sum (const atmsim_sbm::ConstraintSlotDescriptor& descriptor,
            const atmsim_sbm::ConstraintWeight* terms,
            const DirFaceViews& low,
            const DirFaceViews& high,
            const int i,
            const int j,
            const int k,
            const int dir,
            const int side,
            const Real tau,
            const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size) noexcept
{
    const int fi = i + (dir == 0 && side > 0 ? 1 : 0);
    const int fj = j + (dir == 1 && side > 0 ? 1 : 0);
    const int fk = k + (dir == 2 && side > 0 ? 1 : 0);
    Real magnitude_flux_sum = Real(0.0);
    for (int t = 0; t < descriptor.weight_count; ++t) {
        const auto& term = terms[descriptor.weight_start + t];
        const Real l = low[dir](fi, fj, fk, term.component);
        const Real h = high[dir](fi, fj, fk, term.component);
        magnitude_flux_sum += amrex::Math::abs(term.coefficient) *
                 (amrex::Math::abs(l) + amrex::Math::abs(h - l));
    }
    return tau * inv_cell_size[dir] * magnitude_flux_sum;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real
pair_face_abs_sum (const int first,
                 const int second,
                 const Real lead_coefficient,
                 const Real trail_coefficient,
                 const DirFaceViews& low,
                 const DirFaceViews& high,
                 const int i,
                 const int j,
                 const int k,
                 const int dir,
                 const int side,
                 const Real tau,
                 const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size) noexcept
{
    const int fi = i + (dir == 0 && side > 0 ? 1 : 0);
    const int fj = j + (dir == 1 && side > 0 ? 1 : 0);
    const int fk = k + (dir == 2 && side > 0 ? 1 : 0);
    const Real l1 = low[dir](fi, fj, fk, first);
    const Real l2 = low[dir](fi, fj, fk, second);
    const Real h1 = high[dir](fi, fj, fk, first);
    const Real h2 = high[dir](fi, fj, fk, second);
    const Real magnitude_flux_sum =
        amrex::Math::abs(lead_coefficient) * (amrex::Math::abs(l1) + amrex::Math::abs(h1 - l1)) +
        amrex::Math::abs(trail_coefficient) * (amrex::Math::abs(l2) + amrex::Math::abs(h2 - l2));
    return tau * inv_cell_size[dir] * magnitude_flux_sum;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real
limit_fraction (const Real margin, const Real drain_sum, const Real scale,
              const Real roundoff) noexcept
{
    if (!(drain_sum > Real(0.0))) { return Real(1.0); }
    return clip_to_unit((margin - roundoff * scale) / drain_sum);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real
primary_reserve_face_adjust (const int mass_state_index,
                                   const int number_state_index,
                                   const Real mass_weight,
                                   const Real number_factor,
                                   const DirFaceViews& low,
                                   const DirFaceViews& high,
                                   const int i,
                                   const int j,
                                   const int k,
                                   const int dir,
                                   const int side,
                                   const Real tau,
                                   const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size)
    noexcept
{
    const int fi = i + (dir == 0 && side > 0 ? 1 : 0);
    const int fj = j + (dir == 1 && side > 0 ? 1 : 0);
    const int fk = k + (dir == 2 && side > 0 ? 1 : 0);
    const Real mass_difference = high[dir](fi, fj, fk, mass_state_index) -
                       low[dir](fi, fj, fk, mass_state_index);
    const Real number_delta = high[dir](fi, fj, fk, number_state_index) -
                         low[dir](fi, fj, fk, number_state_index);
    const Real gradient_flux = std::fma(mass_weight, mass_difference,
                                number_factor * number_delta);
    const Real outward_factor = side > 0 ? Real(1.0) : Real(-1.0);
    return -outward_factor * tau * inv_cell_size[dir] * gradient_flux;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real
property_face_adjust (const PropertyBound& support,
                          const DirFaceViews& low,
                          const DirFaceViews& high,
                          const int i,
                          const int j,
                          const int k,
                          const int dir,
                          const int side,
                          const Real tau,
                          const GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
                          const Real slope,
                          const bool upper) noexcept
{
    const int fi = i + (dir == 0 && side > 0 ? 1 : 0);
    const int fj = j + (dir == 1 && side > 0 ? 1 : 0);
    const int fk = k + (dir == 2 && side > 0 ? 1 : 0);
    const Real property_delta = high[dir](fi, fj, fk, support.property_local_index) -
                           low[dir](fi, fj, fk, support.property_local_index);
    const Real driver_delta = high[dir](fi, fj, fk, support.driver_local_index) -
                          low[dir](fi, fj, fk, support.driver_local_index);
    const Real gradient_flux =
        upper ? slope * driver_delta - property_delta : property_delta - slope * driver_delta;
    const Real outward_factor = side > 0 ? Real(1.0) : Real(-1.0);
    return -outward_factor * tau * inv_cell_size[dir] * gradient_flux;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
consider_upwind_bound (const Array4<const Real>& field,
                      const int i,
                      const int j,
                      const int k,
                      const PropertyBound& support,
                      Real& lower,
                      Real& upper,
                      int& found) noexcept
{
    const Real carrier_fields = field(i, j, k, support.driver_global_index);
    const Real property = field(i, j, k, support.property_global_index);
    if (!amrex::Math::isfinite(carrier_fields) || !amrex::Math::isfinite(property) ||
        carrier_fields < Real(0.0) || property < Real(0.0)) {
        return;
    }
    if (carrier_fields == Real(0.0)) {
        return;
    }
    const Real ratio = property / carrier_fields;
    if (!amrex::Math::isfinite(ratio) || ratio < Real(0.0)) {
        return;
    }
    lower = found == 0 ? ratio : amrex::min(lower, ratio);
    upper = found == 0 ? ratio : amrex::max(upper, ratio);
    found = 1;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
widen_stencil_bounds (const Array4<const Real>& field,
                       const int i,
                       const int j,
                       const int k,
                       const PropertyBound& support,
                       Real& lower,
                       Real& upper,
                       int& found) noexcept
{
    consider_upwind_bound(field, i, j, k, support, lower, upper, found);
    consider_upwind_bound(field, i - 1, j, k, support, lower, upper, found);
    consider_upwind_bound(field, i + 1, j, k, support, lower, upper, found);
    consider_upwind_bound(field, i, j - 1, k, support, lower, upper, found);
    consider_upwind_bound(field, i, j + 1, k, support, lower, upper, found);
    consider_upwind_bound(field, i, j, k - 1, support, lower, upper, found);
    consider_upwind_bound(field, i, j, k + 1, support, lower, upper, found);
}

void
read_terminal_value (const SBMAMRGhostSampler* probe,
                             const int stage,
                             const MultiFab& terminal_input)
{
    if (probe == nullptr || probe->captured_endpoint_device == nullptr ||
        probe->endpoint_flag_device == nullptr ||
        (probe->target_stage >= 0 && probe->target_stage != stage)) {
        return;
    }
    const amrex::IntVect cell = probe->fine_cell;
    const int component = probe->global_comp_id;
    auto* value = probe->captured_endpoint_device;
    auto* hit = probe->endpoint_flag_device;
    for (amrex::MFIter mfi(terminal_input, false); mfi.isValid(); ++mfi) {
        if (!mfi.fabbox().contains(cell)) continue;
        const auto endpoint = terminal_input.const_array(mfi);
        amrex::ParallelFor(amrex::Box(cell, cell),
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                *value = endpoint(i, j, k, component);
                *hit = 1;
            });
    }
}

void
read_stencil (const SBMAMRGhostSampler* probe,
                      const int stage,
                      const MultiFab& edge_filled_input,
                      const MultiFab& terminal_input)
{
    if (probe == nullptr || probe->captured_face_direction != 0 ||
        probe->captured_physical_stencil_device == nullptr ||
        probe->captured_endpoint_stencil_device == nullptr ||
        (probe->captured_stage >= 0 && probe->captured_stage != stage)) {
        return;
    }
    amrex::IntVect lo = probe->captured_face;
    lo[0] -= 2;
    const amrex::Box stencil(lo, probe->captured_face);
    const int first = lo[0];
    const int mass = probe->captured_mass_component;
    const int number = probe->captured_number_component;
    const int property = probe->captured_property_component;
    auto* edge_filled_out = probe->captured_physical_stencil_device;
    auto* terminal_out = probe->captured_endpoint_stencil_device;
    for (amrex::MFIter mfi(terminal_input, false); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.fabbox() & stencil;
        if (!bx.ok()) continue;
        const auto physical = edge_filled_input.const_array(mfi);
        const auto endpoint = terminal_input.const_array(mfi);
        amrex::ParallelFor(bx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                const int offset = 3 * (i - first);
                edge_filled_out[offset] = physical(i, j, k, mass);
                edge_filled_out[offset + 1] = physical(i, j, k, number);
                edge_filled_out[offset + 2] = physical(i, j, k, property);
                terminal_out[offset] = endpoint(i, j, k, mass);
                terminal_out[offset + 1] = endpoint(i, j, k, number);
                terminal_out[offset + 2] = endpoint(i, j, k, property);
            });
    }
}

void
read_face_rates (const SBMAMRGhostSampler* probe,
                         const int stage,
                         const std::vector<int>& members,
                         const std::vector<int>& index_to_slot,
                         const atmsim_ancillary::FaceFluxRate& committed_rate,
                         const atmsim_ancillary::FaceFluxRate& hi_rate,
                         const atmsim_ancillary::FaceFluxRate& lo_rate,
                         const atmsim_ancillary::FaceFluxRate& face_limiter)
{
    if (probe == nullptr || probe->captured_face_direction < 0 ||
        (probe->captured_stage >= 0 && probe->captured_stage != stage) ||
        probe->captured_mass_rate_device == nullptr ||
        probe->captured_number_rate_device == nullptr ||
        probe->captured_property_rate_device == nullptr ||
        probe->captured_high_mass_rate_device == nullptr ||
        probe->captured_high_number_rate_device == nullptr ||
        probe->captured_high_property_rate_device == nullptr ||
        probe->captured_low_mass_rate_device == nullptr ||
        probe->captured_low_number_rate_device == nullptr ||
        probe->captured_low_property_rate_device == nullptr ||
        probe->captured_lambda_device == nullptr ||
        probe->captured_rate_flag_device == nullptr) {
        return;
    }
    const auto member_slot = [&] (const int component) {
        const bool member = std::find(members.begin(), members.end(),
                                      component) != members.end();
        return member
            ? index_to_slot[static_cast<std::size_t>(component)] : -1;
    };
    const int m = member_slot(probe->captured_mass_component);
    const int n = member_slot(probe->captured_number_component);
    const int p = member_slot(probe->captured_property_component);
    if (m < 0 || n < 0 || p < 0) return;

    const int dir = probe->captured_face_direction;
    const amrex::IntVect face = probe->captured_face;
    const amrex::Box face_box(face, face,
                              amrex::IntVect::TheDimensionVector(dir));
    const auto& accepted = committed_rate.dir(dir);
    const auto& high = hi_rate.dir(dir);
    const auto& low = lo_rate.dir(dir);
    const auto& limiter_field = face_limiter.dir(dir);
    auto* am = probe->captured_mass_rate_device;
    auto* an = probe->captured_number_rate_device;
    auto* ap = probe->captured_property_rate_device;
    auto* hm = probe->captured_high_mass_rate_device;
    auto* hn = probe->captured_high_number_rate_device;
    auto* hp = probe->captured_high_property_rate_device;
    auto* lm = probe->captured_low_mass_rate_device;
    auto* ln = probe->captured_low_number_rate_device;
    auto* lp = probe->captured_low_property_rate_device;
    auto* out_limiter = probe->captured_lambda_device;
    auto* out_hit_flag = probe->captured_rate_flag_device;
    for (amrex::MFIter mfi(accepted, amrex::TilingIfNotGPU()); mfi.isValid();
         ++mfi) {
        if (!mfi.tilebox().contains(face)) continue;
        const auto final_view = accepted.const_array(mfi);
        const auto hi_values = high.const_array(mfi);
        const auto lo_values = low.const_array(mfi);
        const auto limiter = limiter_field.const_array(mfi);
        amrex::ParallelFor(face_box,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                am[0] = final_view(i, j, k, m);
                an[0] = final_view(i, j, k, n);
                ap[0] = final_view(i, j, k, p);
                hm[0] = hi_values(i, j, k, m);
                hn[0] = hi_values(i, j, k, n);
                hp[0] = hi_values(i, j, k, p);
                lm[0] = lo_values(i, j, k, m);
                ln[0] = lo_values(i, j, k, n);
                lp[0] = lo_values(i, j, k, p);
                out_limiter[0] = limiter(i, j, k, 0);
                out_hit_flag[0] = 1;
            });
    }
}

}
using namespace atmsim_detail_SBMTransport;

struct SBMSpectralDriver::LevelBuffers
{
    MultiFab anchor;
    MultiFab target;
    MultiFab input_specific;
    MultiFab edge_filled_intensive;
    MultiFab origin_intensive;
    MultiFab reference_intensive;
    MultiFab coarse_fill_flags;
    MultiFab coarse_source_packed;
    MultiFab parent_stage;
    MultiFab lo_trial_field;
    MultiFab cell_limit_ratios;
    MultiFab invalid;
    MultiFab outflow_demand;
    MultiFab measure;
    atmsim_ancillary::FaceFluxRate lo_rate;
    atmsim_ancillary::FaceFluxRate hi_rate;
    atmsim_ancillary::FaceFluxRate committed_rate;
    atmsim_ancillary::FaceFluxRate face_limiter;
    atmsim_ancillary::FaceFluxRate liquid_part_rate;
    atmsim_ancillary::FaceConductanceField face_transfer_coef;
    atmsim_ancillary::FaceFluxRate mixing_flux;
    MultiFab grid_scalar;
    std::array<MultiFab, AMREX_SPACEDIM> grid_raw;
    std::array<MultiFab, 2> grid_side_gate;
    bool grid_metrics_checked{false};
    atmsim_ancillary::StepFluxAccumulator liquid_part_ledger;
    atmsim_ancillary::StepFluxAccumulator bin_ledger;
    SBMAMRSeamLedger* iface_as_coarse{nullptr};
    SBMAMRSeamLedger* iface_as_fine{nullptr};
    std::vector<double> edge_stage_ledger;
    std::vector<double> edge_step_ledger;
    std::uint64_t edge_step_term_count{0};
    amrex::Gpu::DeviceVector<double> edge_partial_sums;
    amrex::Gpu::DeviceVector<double> edge_reduced_sums;
    bool measure_built{false};
    std::array<double, 3> timing_stage_seconds{};
    std::chrono::steady_clock::time_point timing_fine_step_begin{};
};

struct SBMSpectralDriver::DeviceLookupTables
{
    std::vector<GpuGroupRecord> group_entries;
    amrex::Gpu::DeviceVector<ConstraintSlotDescriptor> local_form_array;
    amrex::Gpu::DeviceVector<ConstraintWeight> local_term_list;
    amrex::Gpu::DeviceVector<PropertyBound> local_bounds;
    amrex::Gpu::DeviceVector<PopulationRebinView> pop_list;
    amrex::Gpu::DeviceVector<Real> edges;
    amrex::Gpu::DeviceVector<Real> bin_anchors;
    amrex::Gpu::DeviceVector<int> property_index_list;
    amrex::Gpu::DeviceVector<int> chunk_comp_count;
    std::vector<int> block_starts;
    amrex::Gpu::DeviceVector<PairedGroup> paired_groups;
    amrex::Gpu::DeviceVector<int> paired_members;
    amrex::Gpu::DeviceVector<ConstraintSlotDescriptor> paired_forms;
    std::vector<int> paired_offsets;
};

SBMSpectralDriver::~SBMSpectralDriver () = default;

SBMSpectralDriver::SBMSpectralDriver (const SBMSchema& layout,
                            const int level_total,
                            const int groups_per_chunk_cap,
                            const bool retain_spectral_ledger)
    : m_state_plan(layout),
      m_auxiliary_mapping(layout),
      m_bundles(make_constraint_bundles(layout)),
      m_flat_rules(make_constraint_slot_descriptors(layout)),
      m_prop_attachments(make_companion_support_descriptors(layout)),
      m_closure_chunks(plan_constraint_closure_chunks(layout, groups_per_chunk_cap)),
      m_bundle_limit_per_chunk(groups_per_chunk_cap),
      m_max_rules_per_bundle(m_bundles.size(), 0),
      m_levels(static_cast<std::size_t>(level_total)),
      m_device_tables(std::make_unique<DeviceLookupTables>()),
      m_state_guard(std::make_unique<SBMStateValidator>(layout)),
      m_retain_spectral_ledger(retain_spectral_ledger)
{
    AMREX_ALWAYS_ASSERT(level_total > 0);
    if (AMREX_SPACEDIM != 3) {
        throw std::invalid_argument(
            "SBM M3 mapped transport currently requires three dimensions");
    }
    m_edge_ledger.reset(layout.ncomp());
    for (auto& chunk : m_closure_chunks) {
        std::sort(chunk.components.begin(), chunk.components.end());
    }

    std::vector<ConstraintSlotDescriptor> local_form_list;
    std::vector<ConstraintWeight> local_term_list;
    std::vector<PropertyBound> local_bounds;
    std::vector<PairedGroup> paired_groups;
    std::vector<int> paired_members;
    std::vector<ConstraintSlotDescriptor> paired_forms;
    m_device_tables->group_entries.resize(m_bundles.size());
    std::vector<int> group_block(m_bundles.size(), -1);
    std::vector<int> group_slot(m_bundles.size(), -1);

    for (std::size_t chunk_slot = 0; chunk_slot < m_closure_chunks.size();
         ++chunk_slot) {
        const auto& chunk = m_closure_chunks[chunk_slot];
        m_chunk_component_peak = std::max(
            m_chunk_component_peak,
            static_cast<int>(chunk.components.size()));
        int block_ratio_slots = 0;
        std::vector<int> index_to_slot(
            static_cast<std::size_t>(m_state_plan.ncomp()), -1);
        for (std::size_t local = 0; local < chunk.components.size(); ++local) {
            index_to_slot[static_cast<std::size_t>(chunk.components[local])] =
                static_cast<int>(local);
        }
        m_device_tables->paired_offsets.push_back(
            static_cast<int>(paired_groups.size()));
        for (std::size_t group_pos = 0;
             group_pos < chunk.bundle_indices.size(); ++group_pos) {
            const int bundle_index = chunk.bundle_indices[group_pos];
            const auto& group =
                m_bundles[static_cast<std::size_t>(bundle_index)];
            PairedGroup matching;
            matching.member_begin_index = static_cast<int>(paired_members.size());
            matching.form_begin_index = static_cast<int>(paired_forms.size());
            for (const int member : group.members) {
                paired_members.push_back(
                    index_to_slot[static_cast<std::size_t>(member)]);
            }
            matching.member_count =
                static_cast<int>(paired_members.size()) - matching.member_begin_index;
            group_block[static_cast<std::size_t>(bundle_index)] =
                static_cast<int>(chunk_slot);
            group_slot[static_cast<std::size_t>(bundle_index)] =
                static_cast<int>(group_pos);
            auto& gpu_group_entry =
                m_device_tables
                    ->group_entries[static_cast<std::size_t>(bundle_index)];
            gpu_group_entry.constraint_begin_index =
                static_cast<int>(local_form_list.size());
            gpu_group_entry.bound_begin_index =
                static_cast<int>(local_bounds.size());
            gpu_group_entry.chunk_slot = static_cast<int>(chunk_slot);
            gpu_group_entry.group_pos_index = static_cast<int>(group_pos);

            for (const auto& descriptor : m_flat_rules.constraints) {
                if (descriptor.bundle_index != bundle_index) {
                    continue;
                }
                ConstraintSlotDescriptor local_form_entry = descriptor;
                local_form_entry.weight_start =
                    static_cast<int>(local_term_list.size());
                for (int term_slot = 0; term_slot < descriptor.weight_count;
                     ++term_slot) {
                    auto term =
                        m_flat_rules.terms[static_cast<std::size_t>(
                            descriptor.weight_start + term_slot)];
                    const int comp_slot =
                        index_to_slot[static_cast<std::size_t>(
                            term.component)];
                    if (comp_slot < 0) {
                        throw std::logic_error("SBM closure chunk split an "
                                               "atomic constraint group");
                    }
                    term.component = comp_slot;
                    local_term_list.push_back(term);
                }
                local_form_entry.bundle_index = static_cast<int>(group_pos);
                local_form_list.push_back(local_form_entry);
                ++gpu_group_entry.linear_form_count;
                if (is_paired_form(group, m_state_plan, descriptor.constraint_ordinal)) {
                    paired_forms.push_back(local_form_entry);
                }
            }
            matching.form_count =
                static_cast<int>(paired_forms.size()) - matching.form_begin_index;
            const int expected_forms =
                (group.moment_scheme == MomentDegree::DoubleMoment ? 2 : 1) +
                static_cast<int>(group.companion_property_indices.size());
            if (matching.form_count != expected_forms) {
                throw std::logic_error("SBM transport group " + group.meaning_key +
                                       " lacks the coordinates terrain mixing matches");
            }
            paired_groups.push_back(matching);

            for (const auto& support : m_prop_attachments) {
                if (support.bundle_index != bundle_index) {
                    continue;
                }
                PropertyBound local_bound_entry;
                local_bound_entry.property_global_index = support.property_state_index;
                local_bound_entry.driver_global_index = support.carrier_state_index;
                local_bound_entry.property_local_index =
                    index_to_slot[static_cast<std::size_t>(
                        support.property_state_index)];
                local_bound_entry.driver_local_index =
                    index_to_slot[static_cast<std::size_t>(
                        support.carrier_state_index)];
                local_bound_entry.lower_limit = support.lower_limit;
                local_bound_entry.upper_limit = support.upper_limit;
                local_bound_entry.has_lower_limit = support.has_lower_limit;
                local_bound_entry.has_upper_limit = support.has_upper_limit;
                if (local_bound_entry.property_local_index < 0 ||
                    local_bound_entry.driver_local_index < 0) {
                    throw std::logic_error(
                        "SBM closure chunk split an attached-property group");
                }
                local_bounds.push_back(local_bound_entry);
                ++gpu_group_entry.bound_count;
            }
            if (group.moment_scheme == MomentDegree::DoubleMoment) {
                const auto spectral_group = std::find_if(
                    m_state_plan.pop_list().begin(), m_state_plan.pop_list().end(),
                    [&group](const DistributionSchema& candidate) {
                        return candidate.distribution_id == group.distribution_id;
                    });
                if (spectral_group == m_state_plan.pop_list().end()) {
                    throw std::logic_error(
                        "SBM transport group has no matching spectral_group layout");
                }
                if (group.bin < spectral_group->grid.nbins() - 1) {
                    const int mass_global_index = spectral_group->mass_start + group.bin;
                    const int number_global_index =
                        spectral_group->number_start + group.bin;
                    gpu_group_entry.primary_mass_slot =
                        index_to_slot[static_cast<std::size_t>(mass_global_index)];
                    gpu_group_entry.primary_number_slot =
                        index_to_slot[static_cast<std::size_t>(number_global_index)];
                    if (gpu_group_entry.primary_mass_slot < 0 ||
                        gpu_group_entry.primary_number_slot < 0) {
                        throw std::logic_error(
                            "SBM closure chunk split an interior two-moment "
                            "canonical-reserve group");
                    }
                    const Real lower = spectral_group->grid.edges()[
                        static_cast<std::size_t>(group.bin)];
                    const Real upper = spectral_group->grid.edges()[
                        static_cast<std::size_t>(group.bin + 1)];
                    const Real width = upper - lower;
                    const Real eta =
                        Real(128.0) * std::numeric_limits<Real>::epsilon();
                    gpu_group_entry.primary_mass_coefficient =
                        -(Real(1.0) + eta) / width;
                    gpu_group_entry.primary_number_coefficient =
                        (Real(1.0) - eta) * upper / width;
                    gpu_group_entry.primary_reserve = 1;
                }
            }
            gpu_group_entry.ratio_slot_count = gpu_group_entry.linear_form_count +
                                       2 * gpu_group_entry.bound_count +
                                       gpu_group_entry.primary_reserve;
            gpu_group_entry.ratio_slot_base = block_ratio_slots;
            AMREX_ALWAYS_ASSERT(gpu_group_entry.ratio_slot_count >= 0);
            AMREX_ALWAYS_ASSERT(
                gpu_group_entry.ratio_slot_count <=
                std::numeric_limits<int>::max() - block_ratio_slots);
            block_ratio_slots += gpu_group_entry.ratio_slot_count;
            m_max_rules_per_bundle[static_cast<std::size_t>(bundle_index)] =
                gpu_group_entry.ratio_slot_count;
        }
    }

    auto& device = *m_device_tables;
    device.local_form_array.resize(local_form_list.size());
    device.local_term_list.resize(local_term_list.size());
    device.local_bounds.resize(local_bounds.size());
    if (!local_form_list.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, local_form_list.begin(),
                         local_form_list.end(),
                         device.local_form_array.begin());
    }
    if (!local_term_list.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, local_term_list.begin(),
                         local_term_list.end(), device.local_term_list.begin());
    }
    if (!local_bounds.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, local_bounds.begin(),
                         local_bounds.end(), device.local_bounds.begin());
    }
    std::vector<Real> host_edge_values;
    std::vector<Real> host_pivot_values;
    std::vector<int> host_component_ids;
    std::vector<int> edge_begin_indices, pivot_begin_indices, property_begin_indices;
    for (const auto& spectral_group : m_state_plan.pop_list()) {
        edge_begin_indices.push_back(static_cast<int>(host_edge_values.size()));
        host_edge_values.insert(host_edge_values.end(), spectral_group.grid.edges().begin(),
                          spectral_group.grid.edges().end());
        pivot_begin_indices.push_back(static_cast<int>(host_pivot_values.size()));
        host_pivot_values.insert(host_pivot_values.end(), spectral_group.grid.bin_anchors().begin(),
                           spectral_group.grid.bin_anchors().end());
        property_begin_indices.push_back(
            static_cast<int>(host_component_ids.size()));
        host_component_ids.insert(
            host_component_ids.end(),
            spectral_group.property_state_starts.begin(),
            spectral_group.property_state_starts.end());
    }
    device.edges.resize(host_edge_values.size());
    device.bin_anchors.resize(host_pivot_values.size());
    device.property_index_list.resize(host_component_ids.size());
    if (!host_edge_values.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_edge_values.begin(),
                         host_edge_values.end(), device.edges.begin());
    }
    if (!host_pivot_values.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_pivot_values.begin(),
                         host_pivot_values.end(), device.bin_anchors.begin());
    }
    if (!host_component_ids.empty()) {
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, host_component_ids.begin(),
            host_component_ids.end(), device.property_index_list.begin());
    }
    std::vector<PopulationRebinView> gpu_population_views;
    gpu_population_views.reserve(m_state_plan.pop_list().size());
    for (std::size_t p = 0; p < m_state_plan.pop_list().size(); ++p) {
        const auto& spectral_group = m_state_plan.pop_list()[p];
        auto view = select_population_view(m_state_plan, spectral_group.distribution_id);
        view.edges = device.edges.data() + edge_begin_indices[p];
        view.bin_anchors = spectral_group.grid.bin_anchors().empty()
                          ? nullptr
                          : device.bin_anchors.data() + pivot_begin_indices[p];
        view.property_state_starts =
            spectral_group.property_state_starts.empty()
                ? nullptr
                : device.property_index_list.data() + property_begin_indices[p];
        gpu_population_views.push_back(view);
    }
    device.pop_list.resize(gpu_population_views.size());
    if (!gpu_population_views.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, gpu_population_views.begin(),
                         gpu_population_views.end(), device.pop_list.begin());
    }
    device.paired_groups.resize(paired_groups.size());
    device.paired_members.resize(paired_members.size());
    device.paired_forms.resize(paired_forms.size());
    if (!paired_groups.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, paired_groups.begin(),
                         paired_groups.end(), device.paired_groups.begin());
    }
    if (!paired_members.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, paired_members.begin(),
                         paired_members.end(), device.paired_members.begin());
    }
    if (!paired_forms.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, paired_forms.begin(),
                         paired_forms.end(), device.paired_forms.begin());
    }
    std::vector<int> host_block_components;
    for (const auto& chunk : m_closure_chunks) {
        device.block_starts.push_back(static_cast<int>(host_block_components.size()));
        host_block_components.insert(host_block_components.end(),
                                     chunk.components.begin(), chunk.components.end());
    }
    device.chunk_comp_count.resize(host_block_components.size());
    if (!host_block_components.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_block_components.begin(),
                         host_block_components.end(), device.chunk_comp_count.begin());
    }
}

void
SBMSpectralDriver::define (const int level,
                      const amrex::BoxArray& cell_grids,
                      const amrex::DistributionMapping& dm)
{
    AMREX_ALWAYS_ASSERT(level >= 0 &&
                        level < static_cast<int>(m_levels.size()));
    AMREX_ALWAYS_ASSERT(m_levels[static_cast<std::size_t>(level)] == nullptr);
    int widest_chunk_span = 0;
    int max_block_ratio_slots = 0;
    for (const auto& chunk : m_closure_chunks) {
        widest_chunk_span = std::max(
            widest_chunk_span, static_cast<int>(chunk.components.size()));
        int block_ratio_slots = 0;
        for (const int group : chunk.bundle_indices) {
            block_ratio_slots +=
                m_max_rules_per_bundle[static_cast<std::size_t>(group)];
        }
        max_block_ratio_slots =
            std::max(max_block_ratio_slots, block_ratio_slots);
    }
    auto data = std::make_unique<LevelBuffers>();
    m_state_guard->allocate_level_flags(level, cell_grids, dm);
    const int ncomp = m_state_plan.ncomp();
    data->anchor.define(cell_grids, dm, ncomp, 0);
    data->target.define(cell_grids, dm, ncomp, 0);
    data->input_specific.define(cell_grids, dm, ncomp, 2);
    data->edge_filled_intensive.define(cell_grids, dm, ncomp, 2);
    data->origin_intensive.define(cell_grids, dm, ncomp, 2);
    data->reference_intensive.define(cell_grids, dm, ncomp, 2);
    if (level > 0) {
        data->coarse_fill_flags.define(cell_grids, dm, 3, 2);
    }
    data->lo_trial_field.define(cell_grids, dm, widest_chunk_span, 0);
    data->cell_limit_ratios.define(cell_grids, dm,
                             std::max(1, max_block_ratio_slots), 1);
    data->invalid.define(cell_grids, dm, 1, 0);
    data->outflow_demand.define(cell_grids, dm, 1, 0);
    data->measure.define(cell_grids, dm, 1, 0);
    data->lo_rate.define(cell_grids, dm, widest_chunk_span, 0);
    data->hi_rate.define(cell_grids, dm, widest_chunk_span, 0);
    data->committed_rate.define(cell_grids, dm, widest_chunk_span, 0);
    data->face_limiter.define(cell_grids, dm, 1, 0);
    data->liquid_part_rate.define(cell_grids, dm, 2, 0);
    data->liquid_part_ledger.define(cell_grids, dm, 2);
    if (m_retain_spectral_ledger && m_levels.size() > 1) {
        data->bin_ledger.define(cell_grids, dm, ncomp);
    }
    data->anchor.setVal(Real(0.0));
    data->target.setVal(Real(0.0));
    data->invalid.setVal(Real(0.0));
    data->liquid_part_rate.setVal(Real(0.0));
    data->edge_stage_ledger.assign(
        static_cast<std::size_t>(2 * domain_face_count * ncomp + 1), 0.0);
    data->edge_step_ledger.assign(
        static_cast<std::size_t>(2 * domain_face_count * ncomp), 0.0);
    data->edge_reduced_sums.resize(
        static_cast<std::size_t>(2 * domain_face_count * ncomp));
    m_levels[static_cast<std::size_t>(level)] = std::move(data);
}

void
SBMSpectralDriver::bind_edge_config (const SBMDomainFaceConfig& config)
{
    const int ncomp = m_state_plan.ncomp();
    std::vector<Real> host_prescribed_inflow(
        static_cast<std::size_t>(domain_face_count * ncomp), Real(0.0));
    for (int face = 0; face < domain_face_count; ++face) {
        if (config.kind[static_cast<std::size_t>(face)] !=
            AdvectionFaceCondition::ImposedInflow) {
            continue;
        }
        const auto& z = config.inflow_heights[static_cast<std::size_t>(face)];
        std::string reason;
        if (!check_inflow_profile(m_state_plan, z, reason)) {
            throw std::invalid_argument(std::string("SBM inflow spectrum at ") +
                                        face_label(face) + " is not is_feasible: " + reason);
        }
        std::copy(z.begin(), z.end(),
                  host_prescribed_inflow.begin() + static_cast<std::ptrdiff_t>(face * ncomp));
    }
    std::string reason;
    if (!validate_mixing_face_config(m_mix_config, config, reason)) {
        throw std::invalid_argument(reason);
    }
    m_edge_config = config;
    m_edge_feed_device.resize(host_prescribed_inflow.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_prescribed_inflow.begin(),
                     host_prescribed_inflow.end(), m_edge_feed_device.begin());
    apply_mixing_bc();
}

void
SBMSpectralDriver::restore_boundary_tally (const SBMBoundaryBudget& flux_tally)
{
    if (flux_tally.ncomp != m_state_plan.ncomp() ||
        flux_tally.outward.size() != m_edge_ledger.outward.size() ||
        flux_tally.magnitude_flux_sum.size() != m_edge_ledger.magnitude_flux_sum.size()) {
        throw std::invalid_argument(
            "SBM boundary flux_tally does not match the active spectral layout");
    }
    m_edge_ledger = flux_tally;
}

void
SBMSpectralDriver::configure_particle_mixing (const ParticleExchangeConfig& config,
                                   const atmsim_ancillary::DiffusionGrid mesh,
                                   const TerrainMixingVerdict terrain)
{
    std::string reason;
    if (!validate_particle_exchange_config(config, reason)) {
        throw std::invalid_argument("SBM particle mixing: " + reason);
    }
    if (config.policy != ParticleExchangePolicy::None &&
        mesh == atmsim_ancillary::DiffusionGrid::VaryingSpacing && !terrain.accept) {
        throw std::invalid_argument(
            "SBM particle mixing: the terrain-fitted (VaryingSpacing) stage operator "
            "is not qualified");
    }
    if (!validate_mixing_face_config(config, m_edge_config, reason)) {
        throw std::invalid_argument(reason);
    }
    m_mix_config = config;
    m_mix_grid = mesh;
    m_terrain_agrees = terrain.match;
    apply_mixing_bc();
}

bool
SBMSpectralDriver::validate_terrain_mesh (const int level, const MultiFab& z_node_heights,
                                      std::string& reason) const
{
    reason.clear();
    if (!has_particle_mixing() || m_mix_grid != atmsim_ancillary::DiffusionGrid::VaryingSpacing) {
        return true;
    }
    AMREX_ALWAYS_ASSERT(is_defined(level));
    return check_grid_mixing_mesh(
        z_node_heights, m_levels[static_cast<std::size_t>(level)]->target.boxArray(), Real(1.0), reason);
}

void
SBMSpectralDriver::apply_mixing_bc ()
{
    amrex::BCRec bc;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const auto type = [&] (const int face) {
            return m_edge_config.diffusion[static_cast<std::size_t>(face)] ==
                           atmsim_ancillary::FaceBoundaryType::Closed
                       ? AtmSimBCType::foextrap : AtmSimBCType::ext_dir;
        };
        bc.setLo(dir, type(dir));
        bc.setHi(dir, type(dir + AMREX_SPACEDIM));
    }
    m_mix_bc_device.resize(1);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, &bc, &bc + 1, m_mix_bc_device.begin());
}

SBMMixingOperands
build_mixing_operands (const SBMSpectralDriver& transport,
                          const MultiFab* turbulent_diffusivity,
                          const amrex::Vector<std::unique_ptr<MultiFab>>& mapfac,
                          const MultiFab* ax,
                          const MultiFab* ay,
                          const Real* stretch_dz_ptr,
                          const MultiFab* z_node_heights,
                          const MultiFab* z_cc_field)
{
    SBMMixingOperands inputs;
    if (transport.mixing_config().policy == ParticleExchangePolicy::HostTracer) {
        inputs.turbulent_diffusivity = turbulent_diffusivity;
    }
    auto& metrics = inputs.metrics;
    metrics.mesh = transport.diffusion_grid_kind();
    metrics.mapfac_ux = mapfac[MapFactorField::u_x].get();
    metrics.mf_u_yface = mapfac[MapFactorField::u_y].get();
    metrics.mf_v_xface = mapfac[MapFactorField::v_x].get();
    metrics.mapfac_vy = mapfac[MapFactorField::v_y].get();
    metrics.mf_scale_x = mapfac[MapFactorField::m_x].get();
    metrics.mf_scale_y = mapfac[MapFactorField::m_y].get();
    if (metrics.mesh == atmsim_ancillary::DiffusionGrid::GradedSpacing) {
        metrics.ax = ax;
        metrics.ay = ay;
        metrics.stretch_dz_ptr = stretch_dz_ptr;
    } else if (metrics.mesh == atmsim_ancillary::DiffusionGrid::VaryingSpacing) {
        metrics.ax = ax;
        metrics.ay = ay;
        metrics.z_node_heights = z_node_heights;
        inputs.z_cc_field = z_cc_field;
    }
    return inputs;
}

void
SBMSpectralDriver::bind_amr_flux_registers (
    const int level, SBMAMRSeamLedger* coarse_side_ledger,
    SBMAMRSeamLedger* as_fine)
{
    if (!is_defined(level)) {
        throw std::logic_error("SBM transport level must be defined before binding AMR registers");
    }
    auto& data = *m_levels[static_cast<std::size_t>(level)];
    data.iface_as_coarse = coarse_side_ledger;
    data.iface_as_fine = as_fine;
}

bool
SBMSpectralDriver::open_physical_step (const int level, const double step_t_begin,
                                   const double step_stop_time,
                                   std::string& diagnostic)
{
    diagnostic.clear();
    if (!is_defined(level)) {
        diagnostic = "SBM transport physical step requires a defined level";
        return false;
    }
    auto& data = *m_levels[static_cast<std::size_t>(level)];
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    if (level == 0) {
        m_window_limiter_active_bundles = 0;
        m_window_limiter_changed_rate = false;
        m_window_carrier_linf = Real(0.0);
        m_window_accepted_rate_linf = Real(0.0);
    }
#endif
    if (data.iface_as_coarse &&
        !data.iface_as_coarse->open_level_step(
            true, step_t_begin, step_stop_time, diagnostic)) {
        return false;
    }
    if (data.iface_as_fine &&
        !data.iface_as_fine->open_level_step(
            false, step_t_begin, step_stop_time, diagnostic)) {
        return false;
    }
    return true;
}

bool
SBMSpectralDriver::commit_physical_step (const int level,
                                    const double step_t_begin,
                                    const double step_stop_time,
                                    std::string& diagnostic)
{
    diagnostic.clear();
    if (!is_defined(level)) {
        diagnostic = "SBM transport physical-step acceptance requires a defined level";
        return false;
    }
    auto& data = *m_levels[static_cast<std::size_t>(level)];
    if (data.iface_as_coarse &&
        !data.iface_as_coarse->commit_level_step(
            true, step_t_begin, step_stop_time, diagnostic)) {
        return false;
    }
    if (data.iface_as_fine &&
        !data.iface_as_fine->commit_level_step(
            false, step_t_begin, step_stop_time, diagnostic)) {
        return false;
    }
    return true;
}

bool
SBMSpectralDriver::recompute_level_measure (const int level,
                                      const MultiFab& detJ,
                                      const MultiFab& mx,
                                      const MultiFab& my,
                                      std::string& diagnostic)
{
    diagnostic.clear();
    if (!is_defined(level)) {
        diagnostic =
            "static mapped measure requires a defined SBM transport level";
        return false;
    }
    auto& data = *m_levels[static_cast<std::size_t>(level)];
    data.measure_built = false;
    if (!atmsim_ancillary::BuildCellMeasure(data.measure, detJ, mx, my,
                                               diagnostic))
        return false;
    data.measure_built = true;
    data.grid_metrics_checked = false;
    return true;
}

void
SBMSpectralDriver::integrate_host_stage (
    const int level, const atmsim_ancillary::HostTimeScheme method,
    const int stage, const double step_t_before, const double stage_in_time,
    const double stage_out_time, const double host_stage_dt,
    SBMLevelStore& state_registry, const MultiFab& cons_state_old,
    const MultiFab& cons_state_new, MultiFab& cons_stage_data,
    const MultiFab& mean_xmom, const MultiFab& mean_ymom,
    const MultiFab& mean_zmom, const amrex::Geometry& geometry,
    const int cloud_state_index, const int rain_state_index,
    const SBMAMRCoarseSnapshot* parent,
    const SBMMixingOperands* mixing)
{
    if (!m_host_stepper_logged) {
        amrex::Print() << "SBM transport host integrator: "
                       << atmsim_ancillary::HostSchemeName(method) << "\n";
        m_host_stepper_logged = true;
    }
    run_stage_update(level, method, stage, step_t_before, stage_in_time, stage_out_time,
                  host_stage_dt, state_registry, cons_state_old, cons_state_new,
                  cons_stage_data, mean_xmom, mean_ymom, mean_zmom, geometry,
                  cloud_state_index, rain_state_index, parent, mixing);
}

void
SBMSpectralDriver::run_stage_update (const int level,
                             const atmsim_ancillary::HostTimeScheme method,
                             const int stage,
                             const double step_t_before,
                             const double stage_in_time,
                             const double stage_out_time,
                             const double host_stage_dt,
                             SBMLevelStore& state_registry,
                             const MultiFab& conserved_base,
                             const MultiFab& conserved_stage_in,
                             MultiFab& conserved_stage_out,
                             const MultiFab& mean_xmom,
                             const MultiFab& mean_ymom,
                             const MultiFab& mean_zmom,
                             const amrex::Geometry& geometry,
                             const int cloud_state_index,
                             const int rain_state_index,
                             const SBMAMRCoarseSnapshot* parent,
                             const SBMMixingOperands* mixing)
{
    AMREX_ALWAYS_ASSERT(is_defined(level));
    auto& data = *m_levels[static_cast<std::size_t>(level)];
    const bool timed_coarse_fill =
        parent != nullptr && parent->timed_coarse_fill;
    using SteadyTimer = std::chrono::steady_clock;
    const auto timing_stage_begin = timed_coarse_fill
        ? SteadyTimer::now() : SteadyTimer::time_point{};
    if (timed_coarse_fill && stage == 0) {
        data.timing_stage_seconds.fill(0.0);
        data.timing_fine_step_begin = timing_stage_begin;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        data.measure_built,
        "SBM M3 cannot advance before its static mapped measure is built");
    AMREX_ALWAYS_ASSERT(state_registry.is_defined(level));
    for (int face = 0; face < domain_face_count; ++face) {
        const bool wrapped_face =
            m_edge_config.kind[static_cast<std::size_t>(face)] ==
            AdvectionFaceCondition::Periodic;
        if (wrapped_face != geometry.isPeriodic(face % AMREX_SPACEDIM)) {
            amrex::Abort(std::string("SBM physical boundary ") + face_label(face) +
                         " does not match the periodicity of the level geometry");
        }
    }
    const bool outer_faces = !geometry.isAllPeriodic();
    const bool mixing_on = has_particle_mixing();
    if (mixing_on != (mixing != nullptr)) {
        amrex::Abort(mixing_on
            ? std::string("SBM particle mixing ") + particle_exchange_name(m_mix_config.policy) +
                  " received no stage mixing inputs"
            : std::string("SBM transport received stage mixing inputs without a "
                          "particle mixing policy"));
    }
    if (mixing_on) {
        if (mixing->metrics.mesh != m_mix_grid) {
            amrex::Abort("SBM particle mixing received metrics for another mesh than "
                         "the one installed with its policy");
        }
    }
    const bool grid_mixing =
        mixing_on && m_mix_grid == atmsim_ancillary::DiffusionGrid::VaryingSpacing;
    if (grid_mixing) {
        const MultiFab* z_cc_field = mixing->z_cc_field;
        const MultiFab* z_node_heights = mixing->metrics.z_node_heights;
        std::string reason;
        if (level != 0 || parent != nullptr) {
            reason = "is qualified on one level only";
        } else if (m_edge_config.kind[2] != AdvectionFaceCondition::SolidWall ||
                   m_edge_config.kind[2 + AMREX_SPACEDIM] != AdvectionFaceCondition::SolidWall) {
            reason = "requires walls at the bottom and top";
        } else if (geometry.Domain().length(2) < 3) {
            reason = "requires three cells in each column to extend the stage input past a wall";
        } else if (z_cc_field == nullptr || !atmsim_ancillary::SameBoxLayout(*z_cc_field, data.target) ||
                   !z_cc_field->nGrowVect().allGE(amrex::IntVect(2)) || z_node_heights == nullptr ||
                   !z_node_heights->nGrowVect().allGE(amrex::IntVect(1))) {
            reason = "requires ATMSIM's cell-center heights with two ghost cells and nodal "
                     "heights with one";
        }
        if (reason.empty() && !data.grid_metrics_checked) {
            const std::string mismatch = shared_metric_drift(mixing->metrics, geometry);
            if (!mismatch.empty()) {
                reason = "requires both copies of every face shared by two boxes, or by a "
                         "box and its periodic image, to read one metric, but " + mismatch +
                         "; sync them with OverrideSync, as ATMSIM does its nodal heights";
            }
            data.grid_metrics_checked = true;
        }
        if (!reason.empty()) {
            amrex::Abort("SBM terrain-fitted particle mixing " + reason);
        }
    }

    atmsim_ancillary::StageRecurrence recipe;
    std::string diagnostic;
    if (!atmsim_ancillary::MakeAncillaryStageRecipe(
            method, stage, host_stage_dt, recipe, diagnostic)) {
        amrex::Abort("SBM M3 stage recipe: " + diagnostic);
    }
    if (!std::isfinite(step_t_before) || !std::isfinite(stage_in_time) ||
        !std::isfinite(stage_out_time)) {
        amrex::Abort("SBM M3 received a nonfinite semantic time");
    }
    if (!state_registry.step_in_progress(level)) {
        amrex::Abort("SBM M3 stage requires a state-manager begin-step transition at ATMSIM::Advance");
    }
    const MultiFab& spectrum = stage == 0
                                   ? state_registry.old_state(level)
                                   : state_registry.new_state(level);
    const double spectrum_clock = stage == 0
                                     ? state_registry.old_time(level)
                                     : state_registry.new_time(level);
    const double expected_state_time = stage == 0 ? step_t_before : stage_in_time;
    if (spectrum_clock != expected_state_time || stage_in_time != spectrum_clock) {
        std::ostringstream message;
        message.precision(17);
        message << "SBM M3 spectral input time mismatch at level " << level
                << " stage " << stage << ": expected " << expected_state_time
                << " and requested input time " << stage_in_time
                << ", got " << spectrum_clock;
        amrex::Abort(message.str());
    }
    AMREX_ALWAYS_ASSERT(spectrum.nComp() == m_state_plan.ncomp());
    AMREX_ALWAYS_ASSERT(atmsim_ancillary::SameBoxLayout(spectrum, data.target));
    AMREX_ALWAYS_ASSERT(
        atmsim_ancillary::SameBoxLayout(spectrum, conserved_base));
    AMREX_ALWAYS_ASSERT(
        atmsim_ancillary::SameBoxLayout(spectrum, conserved_stage_in));
    AMREX_ALWAYS_ASSERT(
        atmsim_ancillary::SameBoxLayout(spectrum, conserved_stage_out));
    AMREX_ALWAYS_ASSERT(atmsim_ancillary::SameBoxLayout(spectrum, data.measure));
    AMREX_ALWAYS_ASSERT(conserved_base.nComp() > ConsDensity_comp &&
                        conserved_stage_in.nComp() > ConsDensity_comp &&
                        conserved_stage_out.nComp() > ConsDensity_comp);
    if (stage == 0) {
        if (data.liquid_part_ledger.step_in_progress()) {
            amrex::Abort("SBM M3 received stage 0 before the previous timestep "
                         "completed");
        }
        MultiFab::Copy(data.anchor, spectrum, 0, 0, m_state_plan.ncomp(), 0);
    } else if (!data.liquid_part_ledger.step_in_progress() ||
               data.liquid_part_ledger.pending_stage() != stage) {
        amrex::Abort("SBM M3 stage arrived before stage 0 or out of order");
    }
    if (data.bin_ledger.is_defined() &&
        !data.bin_ledger.enter_stage(method, stage, step_t_before,
                                          recipe, diagnostic)) {
        amrex::Abort("SBM M4a spectral face-flux_tally stage sequence: " + diagnostic);
    }
    if (data.iface_as_coarse &&
        !data.iface_as_coarse->enter_stage(
            true, method, stage, step_t_before, diagnostic)) {
        amrex::Abort("SBM YA coarse-side stage sequence: " + diagnostic);
    }
    if (data.iface_as_fine &&
        !data.iface_as_fine->enter_stage(
            false, method, stage, step_t_before, diagnostic)) {
        amrex::Abort("SBM YA fine-side stage sequence: " + diagnostic);
    }

    const MultiFab& trial_specific =
        recipe.limiter_base_state == atmsim_ancillary::LimiterBaseState::StepStart
            ? data.anchor
            : spectrum;
    const MultiFab& trial_density =
        recipe.limiter_base_state == atmsim_ancillary::LimiterBaseState::StepStart
            ? conserved_base
            : conserved_stage_in;
    if (!atmsim_ancillary::CheckPositiveFiniteComponent(conserved_stage_out,
                                                        ConsDensity_comp, diagnostic)) {
        std::ostringstream message;
        message.precision(17);
        message << "SBM M3 target density at level " << level << " stage "
                << stage << " (input=" << stage_in_time << ", target="
                << stage_out_time << ") is invalid: " << diagnostic
                << "; valid-cell min=" << conserved_stage_out.min(ConsDensity_comp)
                << " max=" << conserved_stage_out.max(ConsDensity_comp);
        amrex::Abort(message.str());
    }

#ifdef ATMSIM_SBM_AMR_QUALIFICATION
    if (m_zero_flow_checks_on) {
        m_window_carrier_linf = std::max(
            m_window_carrier_linf,
            std::max({mean_xmom.norminf(0), mean_ymom.norminf(0),
                      mean_zmom.norminf(0)}));
    }
#endif

    make_intensive(data.input_specific, spectrum, conserved_stage_in,
                    geometry.periodicity(), "input");
    make_intensive(data.origin_intensive, trial_specific, trial_density,
                    geometry.periodicity(), "limiter-trial base");
    make_intensive(data.reference_intensive, data.anchor, conserved_base,
                    geometry.periodicity(), "old-step anchor");

    if (level > 0) {
        if (parent == nullptr || parent->coarse_cons_old == nullptr ||
            parent->parent_state_new == nullptr ||
            !state_registry.old_is_ready(level - 1) ||
            !state_registry.new_is_ready(level - 1)) {
            amrex::Abort("fine SBM stage is missing its accepted coarse "
                         "spectral/density endpoint bracket");
        }
        const MultiFab& coarse_bin_prev = state_registry.old_state(level - 1);
        const MultiFab& coarse_bin_next = state_registry.new_state(level - 1);
        fill_coarse_parent_halo(
            data.input_specific, data.coarse_fill_flags,
            coarse_bin_prev, coarse_bin_next, spectrum,
            conserved_stage_in, *parent, geometry,
            m_closure_chunks, m_chunk_component_peak, stage_in_time,
            state_registry.old_time(level - 1),
            state_registry.new_time(level - 1), level, stage, "input",
            data.coarse_source_packed, data.parent_stage,
            parent->ghost_sampler, &m_split_ghost_audited);
        const double origin_time =
            recipe.limiter_base_state ==
                    atmsim_ancillary::LimiterBaseState::StepStart
                ? step_t_before : stage_in_time;
        fill_coarse_parent_halo(
            data.origin_intensive, data.coarse_fill_flags,
            coarse_bin_prev, coarse_bin_next, trial_specific,
            trial_density, *parent, geometry,
            m_closure_chunks, m_chunk_component_peak, origin_time,
            state_registry.old_time(level - 1),
            state_registry.new_time(level - 1), level, stage,
            "limiter-base", data.coarse_source_packed, data.parent_stage,
            parent->ghost_sampler);
        fill_coarse_parent_halo(
            data.reference_intensive, data.coarse_fill_flags,
            coarse_bin_prev, coarse_bin_next, data.anchor,
            conserved_base, *parent, geometry,
            m_closure_chunks, m_chunk_component_peak, step_t_before,
            state_registry.old_time(level - 1),
            state_registry.new_time(level - 1), level, stage, "anchor",
            data.coarse_source_packed, data.parent_stage,
            parent->ghost_sampler);
    } else if (parent != nullptr) {
        amrex::Abort("coarse SBM stage unexpectedly received a parent bracket");
    }
    if (outer_faces) {
        for (MultiFab* intensive : {&data.input_specific, &data.origin_intensive,
                                    &data.reference_intensive}) {
            fill_outer_halo(*intensive, geometry, m_edge_config,
                                 m_edge_feed_device.data());
        }
    }
    MultiFab::Copy(data.edge_filled_intensive, data.input_specific, 0, 0,
                   m_state_plan.ncomp(), 2);

    data.invalid.setVal(Real(0.0));
    const auto pop_list = m_device_tables->pop_list.data();
    const int num_populations =
        static_cast<int>(m_state_plan.pop_list().size());
    const bool transform_halo = level > 0;
    MultiFab& transform_bad_flags =
        transform_halo ? data.coarse_fill_flags : data.invalid;
    const int transform_halo_width = transform_halo ? 2 : 0;
    if (transform_halo) {
        data.coarse_fill_flags.setVal(Real(0.0), 0, 1, transform_halo_width);
    }
    for (amrex::MFIter mfi(data.input_specific,
                           transform_halo ? false : amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box bx = transform_halo ? mfi.fabbox() : mfi.tilebox();
        const auto input = data.input_specific.array(mfi);
        const auto invalid = transform_bad_flags.array(mfi);
        const auto terminal_populations = pop_list;
        amrex::ParallelFor(
            bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                int cell_bad_flag = 0;
                for (int p = 0; p < num_populations; ++p) {
                    const auto& pop = terminal_populations[p];
                    if (pop.moment_scheme != MomentDegree::DoubleMoment) {
                        continue;
                    }
                    for (int bin = 0; bin < pop.nbins; ++bin) {
                        const int mass_index = pop.mass_start + bin;
                        const int number_index = pop.number_start + bin;
                        atmsim_sbm::EdgeMapResult endpoint;
                        if (!atmsim_sbm::try_moments_to_edges(
                                input(i, j, k, number_index),
                                input(i, j, k, mass_index), pop.edges[bin],
                                pop.edges[bin + 1], endpoint)) {
                            cell_bad_flag = 1;
                        } else {
                            input(i, j, k, mass_index) = endpoint.L;
                            input(i, j, k, number_index) = endpoint.H;
                        }
                    }
                }
                invalid(i, j, k, 0) = static_cast<Real>(cell_bad_flag);
            });
    }
    if (parent != nullptr) {
        read_terminal_value(parent->ghost_sampler, stage,
                                    data.input_specific);
        for (const auto* probe :
             {parent->ghost_sampler, parent->secondary_ghost_sampler}) {
            read_stencil(probe, stage, data.edge_filled_intensive,
                                 data.input_specific);
        }
    }
    if (transform_bad_flags.max(0, transform_halo_width) != Real(0.0)) {
        amrex::Abort("SBM M3 input spectrum could not be represented in "
                     "endpoint-number coordinates");
    }
    data.input_specific.FillBoundary(geometry.periodicity());
    if (outer_faces) {
        check_outer_face_drivers({&mean_xmom, &mean_ymom, &mean_zmom}, geometry,
                                     m_edge_config, level, stage);
    }

    const auto inv_dx = geometry.InvCellSizeArray();
    const Real tau = static_cast<Real>(recipe.limiter_dt);
    const auto mixing_edge =
        particle_exchange_boundary(m_edge_config, {&mean_xmom, &mean_ymom, &mean_zmom});
    if (mixing_on) {
        if (!data.face_transfer_coef.is_defined()) {
            data.face_transfer_coef.define(data.measure.boxArray(),
                                         data.measure.DistributionMap(), 1, 0);
            data.mixing_flux.define(data.measure.boxArray(),
                                    data.measure.DistributionMap(),
                                    data.lo_rate.nComp(), 0);
        }
        if (!build_particle_exchange_transmissibility(
                m_mix_config, geometry, mixing->metrics, trial_density, ConsDensity_comp,
                mixing->turbulent_diffusivity, mixing_edge, data.face_transfer_coef,
                diagnostic)) {
            amrex::Abort("SBM stage particle mixing at level " + std::to_string(level) +
                         " stage " + std::to_string(stage) + ": " + diagnostic);
        }
    }
    if (grid_mixing) {
        const auto& cell_grids = data.measure.boxArray();
        const auto& dm = data.measure.DistributionMap();
        if (!data.grid_scalar.ok()) {
            const amrex::IntVect z_unit_shift(0, 0, 1);
            data.grid_scalar.define(cell_grids, dm, m_chunk_component_peak, 2);
            data.grid_raw[0].define(amrex::convert(cell_grids, amrex::IntVect(1, 0, 0)), dm,
                                       m_chunk_component_peak, z_unit_shift);
            data.grid_raw[1].define(amrex::convert(cell_grids, amrex::IntVect(0, 1, 0)), dm,
                                       m_chunk_component_peak, z_unit_shift);
            data.grid_raw[2].define(amrex::convert(cell_grids, amrex::IntVect(0, 0, 1)), dm,
                                       m_chunk_component_peak, 0);
            data.grid_side_gate[0].define(amrex::convert(cell_grids, amrex::IntVect(1, 0, 0)),
                                             dm, 1, z_unit_shift);
            data.grid_side_gate[1].define(amrex::convert(cell_grids, amrex::IntVect(0, 1, 0)),
                                             dm, 1, z_unit_shift);
        }
        for (int dir = 0; dir < 2; ++dir) {
            if (!geometry.isPeriodic(dir)) {
                fill_side_gate_mask(data.grid_side_gate[static_cast<std::size_t>(dir)], dir,
                                    mixing_edge, geometry);
            }
        }
    }
    data.outflow_demand.setVal(Real(0.0));
    for (amrex::MFIter mfi(data.outflow_demand, amrex::TilingIfNotGPU());
         mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto fx = mean_xmom.const_array(mfi);
        const auto fy = mean_ymom.const_array(mfi);
        const auto fz = mean_zmom.const_array(mfi);
        const auto rho = trial_density.const_array(mfi);
        const auto omega = data.measure.const_array(mfi);
        const auto out = data.outflow_demand.array(mfi);
        const auto inv_cell_size = inv_dx;
        if (mixing_on) {
            const auto tx = data.face_transfer_coef.dir(0).const_array(mfi);
            const auto ty = data.face_transfer_coef.dir(1).const_array(mfi);
            const auto tz = data.face_transfer_coef.dir(2).const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j,
                                                        int k) noexcept {
                out(i, j, k, 0) = tau *
                    atmsim_ancillary::CombinedOutflowDemandRate(
                        fx(i + 1, j, k, 0), fx(i, j, k, 0),
                        fy(i, j + 1, k, 0), fy(i, j, k, 0),
                        fz(i, j, k + 1, 0), fz(i, j, k, 0),
                        tx(i + 1, j, k, 0), tx(i, j, k, 0),
                        ty(i, j + 1, k, 0), ty(i, j, k, 0),
                        tz(i, j, k + 1, 0), tz(i, j, k, 0),
                        omega(i, j, k, 0), rho(i, j, k, ConsDensity_comp), inv_cell_size);
            });
            continue;
        }
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j,
                                                    int k) noexcept {
            out(i, j, k, 0) = tau *
                atmsim_ancillary::OutflowDemandRate(
                    fx(i + 1, j, k, 0), fx(i, j, k, 0),
                    fy(i, j + 1, k, 0), fy(i, j, k, 0),
                    fz(i, j, k + 1, 0), fz(i, j, k, 0),
                    omega(i, j, k, 0), rho(i, j, k, ConsDensity_comp), inv_cell_size);
        });
    }
    const Real max_outflow = data.outflow_demand.max(0);
    const Real courant_tolerance =
        Real(64.0) * std::numeric_limits<Real>::epsilon();
    if (!std::isfinite(max_outflow) ||
        max_outflow > Real(1.0) + courant_tolerance) {
        std::ostringstream message;
        message << (mixing_on
                        ? "SBM combined advection-diffusion outgoing-demand condition failed: max="
                        : "SBM M3 upwind_value outgoing-demand condition failed: max=")
                << max_outflow << " tau=" << tau
                << " (no SBM subcycling is carriedout)";
        if (mixing_on && m_mix_config.policy == ParticleExchangePolicy::HostTracer) {
            message << "; the timestep estimate uses the previous step's eddy soil_vapor_diffusivity "
                       "(none on the first step), so lower sim.cfl or set sim.first_step_dt_scale";
        }
        amrex::Abort(message.str());
    }

    data.liquid_part_rate.setVal(Real(0.0));
    std::fill(data.edge_stage_ledger.begin(), data.edge_stage_ledger.end(), 0.0);
    if (stage == 0) {
        std::fill(data.edge_step_ledger.begin(), data.edge_step_ledger.end(), 0.0);
        data.edge_step_term_count = 0;
    }
    const bool record_edge = outer_faces && recipe.ledger_time_weight != 0.0;
    const int edge_slot_count = 2 * domain_face_count * m_state_plan.ncomp();
    const int edge_box_count = data.committed_rate.dir(0).local_size();
    if (record_edge) {
        data.edge_partial_sums.resize(
            static_cast<std::size_t>(edge_box_count) * static_cast<std::size_t>(edge_slot_count));
        double* partial = data.edge_partial_sums.data();
        amrex::ParallelFor(edge_box_count * edge_slot_count,
            [=] AMREX_GPU_DEVICE(int slot) noexcept { partial[slot] = 0.0; });
    }
    const auto& device = *m_device_tables;
    for (std::size_t chunk_slot = 0; chunk_slot < m_closure_chunks.size();
         ++chunk_slot) {
        const auto& chunk = m_closure_chunks[chunk_slot];
        std::vector<int> index_to_slot(
            static_cast<std::size_t>(m_state_plan.ncomp()), -1);
        for (std::size_t local = 0; local < chunk.components.size(); ++local) {
            index_to_slot[static_cast<std::size_t>(chunk.components[local])] =
                static_cast<int>(local);
        }
        data.lo_rate.setVal(Real(0.0));
        data.hi_rate.setVal(Real(0.0));
        data.committed_rate.setVal(Real(0.0));

        for (amrex::MFIter mfi(data.input_specific, amrex::TilingIfNotGPU());
             mfi.isValid(); ++mfi) {
            const amrex::Box bx = mfi.tilebox();
            const auto z = data.origin_intensive.const_array(mfi);
            const auto mom_view_x = mean_xmom.const_array(mfi);
            const auto mom_view_y = mean_ymom.const_array(mfi);
            const auto mom_view_z = mean_zmom.const_array(mfi);
            auto lower_rate_x = data.lo_rate.dir(0).array(mfi);
            auto lower_rate_y = data.lo_rate.dir(1).array(mfi);
            auto lower_rate_z = data.lo_rate.dir(2).array(mfi);
            for (std::size_t local = 0; local < chunk.components.size();
                 ++local) {
                const int component = chunk.components[local];
                const int comp_slot = static_cast<int>(local);
                const amrex::Box xbx = amrex::surroundingNodes(bx, 0);
                const amrex::Box ybx = amrex::surroundingNodes(bx, 1);
                const amrex::Box zbx = amrex::surroundingNodes(bx, 2);
                amrex::ParallelFor(
                    xbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        const Real carrier_fields = mom_view_x(i, j, k, 0);
                        const Real upwind_value = carrier_fields >= Real(0.0)
                                               ? z(i - 1, j, k, component)
                                               : z(i, j, k, component);
                        lower_rate_x(i, j, k, comp_slot) = carrier_fields * upwind_value;
                    });
                amrex::ParallelFor(
                    ybx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        const Real carrier_fields = mom_view_y(i, j, k, 0);
                        const Real upwind_value = carrier_fields >= Real(0.0)
                                               ? z(i, j - 1, k, component)
                                               : z(i, j, k, component);
                        lower_rate_y(i, j, k, comp_slot) = carrier_fields * upwind_value;
                    });
                amrex::ParallelFor(
                    zbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        const Real carrier_fields = mom_view_z(i, j, k, 0);
                        const Real upwind_value = carrier_fields >= Real(0.0)
                                               ? z(i, j, k - 1, component)
                                               : z(i, j, k, component);
                        lower_rate_z(i, j, k, comp_slot) = carrier_fields * upwind_value;
                    });
            }
        }

        for (amrex::MFIter mfi(data.input_specific, amrex::TilingIfNotGPU());
             mfi.isValid(); ++mfi) {
            const amrex::Box bx = mfi.tilebox();
            const GpuArray<const Array4<Real>, AMREX_SPACEDIM> rate_face_arrs{
                {data.hi_rate.dir(0).array(mfi),
                 data.hi_rate.dir(1).array(mfi),
                 data.hi_rate.dir(2).array(mfi)}};
            for (std::size_t local = 0; local < chunk.components.size();
                 ++local) {
                MakeScalarFluxes(
                    bx, data.input_specific.const_array(mfi),
                    chunk.components[local], rate_face_arrs,
                    static_cast<int>(local), mean_xmom.const_array(mfi),
                    mean_ymom.const_array(mfi), mean_zmom.const_array(mfi),
                    AdvectionMethod::Weno_Order3Z, AdvectionMethod::Weno_Order3Z, Real(0.0), Real(0.0));
            }
        }

        for (const auto& spectral_group : m_state_plan.pop_list()) {
            if (spectral_group.moment_scheme != MomentDegree::DoubleMoment) {
                continue;
            }
            for (int bin = 0; bin < spectral_group.grid.nbins(); ++bin) {
                const int mass_global_index = spectral_group.mass_start + bin;
                const int number_global_index = spectral_group.number_start + bin;
                const int mass_slot =
                    index_to_slot[static_cast<std::size_t>(mass_global_index)];
                const int number_slot =
                    index_to_slot[static_cast<std::size_t>(number_global_index)];
                if (mass_slot < 0 || number_slot < 0) {
                    continue;
                }
                const Real lower =
                    spectral_group.grid.edges()[static_cast<std::size_t>(bin)];
                const Real upper =
                    spectral_group.grid.edges()[static_cast<std::size_t>(bin + 1)];
                for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                    auto& face_flux_acc = data.hi_rate.dir(dir);
                    for (amrex::MFIter mfi(face_flux_acc, amrex::TilingIfNotGPU());
                         mfi.isValid(); ++mfi) {
                        const amrex::Box bx = mfi.tilebox();
                        const auto flux = face_flux_acc.array(mfi);
                        amrex::ParallelFor(
                            bx,
                            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                const Real blo = flux(i, j, k, mass_slot);
                                const Real bhi = flux(i, j, k, number_slot);
                                flux(i, j, k, mass_slot) =
                                    lower * blo + upper * bhi;
                                flux(i, j, k, number_slot) = blo + bhi;
                            });
                    }
                }
            }
        }
        if (outer_faces) {
            apply_outer_donor_band(data.hi_rate, data.lo_rate, geometry);
        }
        if (grid_mixing) {
            make_grid_wide_mixing(
                data.mixing_flux, data.grid_scalar, data.grid_raw,
                data.grid_side_gate, m_mix_config, *mixing, m_mix_bc_device.data(), geometry,
                data.edge_filled_intensive, conserved_stage_in, chunk.components);
            add_paired_grid_mixing(
                data.lo_rate, data.hi_rate, data.mixing_flux, data.face_transfer_coef,
                geometry, data.origin_intensive,
                device.chunk_comp_count.data() + device.block_starts[chunk_slot],
                device.paired_groups.data() + device.paired_offsets[chunk_slot],
                static_cast<int>(chunk.bundle_indices.size()),
                device.paired_members.data(), device.paired_forms.data(),
                device.local_term_list.data(), m_terrain_agrees);
        } else if (mixing_on) {
            add_narrow_stencil_mixing(data.lo_rate, data.mixing_flux, data.face_transfer_coef,
                                 geometry, data.origin_intensive, chunk.components);
            add_wide_stencil_mixing(data.hi_rate, data.mixing_flux, m_mix_config, *mixing,
                                  m_mix_bc_device.data(), mixing_edge, geometry,
                                  data.edge_filled_intensive, conserved_stage_in,
                                  chunk.components);
        }

        data.invalid.setVal(Real(0.0));
        data.cell_limit_ratios.setVal(Real(0.0));
        for (const int bundle_index : chunk.bundle_indices) {
            const auto& group = m_bundles[static_cast<std::size_t>(bundle_index)];
            const auto& gpu_group_ref =
                device.group_entries[static_cast<std::size_t>(bundle_index)];
            AMREX_ALWAYS_ASSERT(gpu_group_ref.ratio_slot_base >= 0);
            AMREX_ALWAYS_ASSERT(gpu_group_ref.ratio_slot_count >= 0);
            AMREX_ALWAYS_ASSERT(
                gpu_group_ref.ratio_slot_base <= data.cell_limit_ratios.nComp());
            AMREX_ALWAYS_ASSERT(
                gpu_group_ref.ratio_slot_count <=
                data.cell_limit_ratios.nComp() - gpu_group_ref.ratio_slot_base);

            for (const int component : group.members) {
                const int comp_slot =
                    index_to_slot[static_cast<std::size_t>(component)];
                AMREX_ALWAYS_ASSERT(comp_slot >= 0);
                for (amrex::MFIter mfi(data.lo_trial_field,
                                       amrex::TilingIfNotGPU());
                     mfi.isValid(); ++mfi) {
                    const amrex::Box bx = mfi.tilebox();
                    const auto u = trial_specific.const_array(mfi);
                    const auto omega = data.measure.const_array(mfi);
                    const auto fx = data.lo_rate.dir(0).const_array(mfi);
                    const auto fy = data.lo_rate.dir(1).const_array(mfi);
                    const auto fz = data.lo_rate.dir(2).const_array(mfi);
                    const auto lo_trial_view = data.lo_trial_field.array(mfi);
                    const Real dx = inv_dx[0], dy = inv_dx[1], dz = inv_dx[2];
                    amrex::ParallelFor(
                        bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                            const Real div =
                                atmsim_ancillary::FaceFluxDivergence(
                                    fx(i + 1, j, k, comp_slot),
                                    fx(i, j, k, comp_slot),
                                    fy(i, j + 1, k, comp_slot),
                                    fy(i, j, k, comp_slot),
                                    fz(i, j, k + 1, comp_slot),
                                    fz(i, j, k, comp_slot), dx, dy, dz);
                            lo_trial_view(i, j, k, comp_slot) =
                                omega(i, j, k, 0) * u(i, j, k, component) -
                                tau * div;
                        });
                }
            }

            const ConstraintSlotDescriptor* local_form_array =
                device.local_form_array.data();
            const ConstraintWeight* local_term_list = device.local_term_list.data();
            const PropertyBound* local_bounds =
                device.local_bounds.data();
            for (amrex::MFIter mfi(data.cell_limit_ratios, amrex::TilingIfNotGPU());
                 mfi.isValid(); ++mfi) {
                const amrex::Box bx = mfi.tilebox();
                const auto lo_trial_view = data.lo_trial_field.const_array(mfi);
                const DirFaceViews lo_face_views{
                    {data.lo_rate.dir(0).const_array(mfi),
                     data.lo_rate.dir(1).const_array(mfi),
                     data.lo_rate.dir(2).const_array(mfi)}};
                const DirFaceViews hi_face_views{
                    {data.hi_rate.dir(0).const_array(mfi),
                     data.hi_rate.dir(1).const_array(mfi),
                     data.hi_rate.dir(2).const_array(mfi)}};
                const auto base = data.origin_intensive.const_array(mfi);
                const auto input =
                    data.edge_filled_intensive.const_array(mfi);
                const auto anchor = data.reference_intensive.const_array(mfi);
                const auto ratios = data.cell_limit_ratios.array(mfi);
                const auto invalid = data.invalid.array(mfi);
                const auto dx = inv_dx;
                const int constraint_begin_index = gpu_group_ref.constraint_begin_index;
                const int linear_form_total = gpu_group_ref.linear_form_count;
                const int bound_begin_index = gpu_group_ref.bound_begin_index;
                const int bound_count = gpu_group_ref.bound_count;
                const int ratio_slot_base = gpu_group_ref.ratio_slot_base;
                const int primary_reserve =
                    gpu_group_ref.primary_reserve;
                const int primary_mass_slot =
                    gpu_group_ref.primary_mass_slot;
                const int primary_number_slot =
                    gpu_group_ref.primary_number_slot;
                const Real primary_mass_coefficient =
                    gpu_group_ref.primary_mass_coefficient;
                const Real primary_number_coefficient =
                    gpu_group_ref.primary_number_coefficient;
                const Real roundoff =
                    Real(128.0) * std::numeric_limits<Real>::epsilon();
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j,
                                                            int k) noexcept {
                    int bad = 0;
                    for (int ci = 0; ci < linear_form_total; ++ci) {
                        const auto& descriptor =
                            local_form_array[constraint_begin_index + ci];
                        Real margin = Real(0.0);
                        Real scale = Real(0.0);
                        for (int t = 0; t < descriptor.weight_count; ++t) {
                            const auto& term =
                                local_term_list[descriptor.weight_start + t];
                            const Real value = lo_trial_view(i, j, k, term.component);
                            margin = std::fma(term.coefficient, value, margin);
                            scale += amrex::Math::abs(term.coefficient * value);
                        }
                        Real drain_sum = Real(0.0);
                        Real magnitude_flux_sum = Real(0.0);
                        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                            const Real lo_delta = face_adjust(
                                descriptor, local_term_list, lo_face_views, hi_face_views,
                                i, j, k, dir, -1, tau, dx);
                            const Real hi_delta = face_adjust(
                                descriptor, local_term_list, lo_face_views, hi_face_views,
                                i, j, k, dir, 1, tau, dx);
                            drain_sum += amrex::max(Real(0.0), -lo_delta) +
                                       amrex::max(Real(0.0), -hi_delta);
                            magnitude_flux_sum += face_abs_sum(descriptor, local_term_list, lo_face_views,
                                                hi_face_views, i, j, k, dir, -1, tau, dx) +
                                     face_abs_sum(descriptor, local_term_list, lo_face_views,
                                                hi_face_views, i, j, k, dir, 1, tau, dx);
                        }
                        if (!amrex::Math::isfinite(margin) ||
                            !amrex::Math::isfinite(drain_sum) ||
                            margin < -roundoff * scale) {
                            bad = 1;
                        }
                        ratios(i, j, k, ratio_slot_base + ci) =
                            limit_fraction(margin, drain_sum, scale + magnitude_flux_sum, roundoff);
                    }

                    for (int si = 0; si < bound_count; ++si) {
                        const auto& support =
                            local_bounds[bound_begin_index + si];
                        Real stencil_min = std::numeric_limits<Real>::infinity();
                        Real stencil_max = -std::numeric_limits<Real>::infinity();
                        int found = 0;
                        widen_stencil_bounds(base, i, j, k, support, stencil_min,
                                              stencil_max, found);
                        widen_stencil_bounds(input, i, j, k, support,
                                              stencil_min, stencil_max, found);
                        widen_stencil_bounds(anchor, i, j, k, support,
                                              stencil_min, stencil_max, found);
                        Real supp_lo_val = found != 0 ? stencil_min : Real(0.0);
                        Real supp_hi_val = found != 0 ? stencil_max : Real(0.0);
                        if (found != 0 && support.has_lower_limit != 0) {
                            supp_lo_val =
                                amrex::max(supp_lo_val, support.lower_limit);
                        }
                        if (found != 0 && support.has_upper_limit != 0) {
                            supp_hi_val =
                                amrex::min(supp_hi_val, support.upper_limit);
                        }
                        if (!amrex::Math::isfinite(supp_lo_val) ||
                            !amrex::Math::isfinite(supp_hi_val) ||
                            supp_lo_val > supp_hi_val) {
                            bad = 1;
                        }

                        const Real property =
                            lo_trial_view(i, j, k, support.property_local_index);
                        const Real carrier_fields =
                            lo_trial_view(i, j, k, support.driver_local_index);
                        for (int side = 0; side < 2; ++side) {
                            const bool upper = side != 0;
                            const Real slope =
                                upper ? supp_hi_val : supp_lo_val;
                            const Real margin =
                                upper ? slope * carrier_fields - property
                                      : property - slope * carrier_fields;
                            const Real scale =
                                amrex::Math::abs(property) +
                                amrex::Math::abs(slope * carrier_fields);
                            Real drain_sum = Real(0.0);
                            Real magnitude_flux_sum = Real(0.0);
                            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                                const Real lo_delta =
                                    property_face_adjust(
                                        support, lo_face_views, hi_face_views, i, j, k,
                                        dir, -1, tau, dx, slope, upper);
                                const Real hi_delta =
                                    property_face_adjust(
                                        support, lo_face_views, hi_face_views, i, j, k,
                                        dir, 1, tau, dx, slope, upper);
                                drain_sum += amrex::max(Real(0.0), -lo_delta) +
                                           amrex::max(Real(0.0), -hi_delta);
                                for (const int side_sign : {-1, 1}) {
                                    magnitude_flux_sum += pair_face_abs_sum(
                                        support.property_local_index, support.driver_local_index,
                                        Real(1.0), slope, lo_face_views, hi_face_views, i, j, k,
                                        dir, side_sign, tau, dx);
                                }
                            }
                            if (!amrex::Math::isfinite(margin) ||
                                !amrex::Math::isfinite(drain_sum) ||
                                margin < -roundoff * scale) {
                                bad = 1;
                            }
                            const int ratio_slot_index =
                                ratio_slot_base + linear_form_total + 2 * si + side;
                            ratios(i, j, k, ratio_slot_index) =
                                limit_fraction(margin, drain_sum, scale + magnitude_flux_sum, roundoff);
                        }
                    }

                    if (primary_reserve != 0) {
                        const Real reserve = std::fma(
                            primary_mass_coefficient,
                            lo_trial_view(i, j, k, primary_mass_slot),
                            primary_number_coefficient *
                                lo_trial_view(i, j, k, primary_number_slot));
                        Real drain_sum = Real(0.0);
                        Real magnitude_flux_sum = Real(0.0);
                        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                            const Real lo_delta =
                                primary_reserve_face_adjust(
                                    primary_mass_slot,
                                    primary_number_slot,
                                    primary_mass_coefficient,
                                    primary_number_coefficient, lo_face_views,
                                    hi_face_views, i, j, k, dir, -1, tau, dx);
                            const Real hi_delta =
                                primary_reserve_face_adjust(
                                    primary_mass_slot,
                                    primary_number_slot,
                                    primary_mass_coefficient,
                                    primary_number_coefficient, lo_face_views,
                                    hi_face_views, i, j, k, dir, 1, tau, dx);
                            drain_sum += amrex::max(Real(0.0), -lo_delta) +
                                       amrex::max(Real(0.0), -hi_delta);
                            for (const int side_sign : {-1, 1}) {
                                magnitude_flux_sum += pair_face_abs_sum(
                                    primary_mass_slot, primary_number_slot,
                                    primary_mass_coefficient,
                                    primary_number_coefficient, lo_face_views,
                                    hi_face_views, i, j, k, dir, side_sign, tau, dx);
                            }
                        }
                        const Real reserve_norm =
                            amrex::Math::abs(primary_mass_coefficient *
                                             lo_trial_view(i, j, k, primary_mass_slot)) +
                            amrex::Math::abs(primary_number_coefficient *
                                             lo_trial_view(i, j, k, primary_number_slot));
                        const int ratio_slot_index =
                            ratio_slot_base + linear_form_total + 2 * bound_count;
                        if (!amrex::Math::isfinite(reserve) ||
                            !amrex::Math::isfinite(drain_sum)) {
                            bad = 1;
                            ratios(i, j, k, ratio_slot_index) = Real(0.0);
                        } else if (reserve <= Real(0.0)) {
                            ratios(i, j, k, ratio_slot_index) = Real(0.0);
                        } else {
                            ratios(i, j, k, ratio_slot_index) = limit_fraction(
                                reserve, drain_sum, reserve_norm + magnitude_flux_sum, roundoff);
                        }
                    }
                    if (bad != 0) {
                        invalid(i, j, k, 0) = Real(1.0);
                    }
                });
            }
        }

        data.cell_limit_ratios.FillBoundary(geometry.periodicity());
        if (mixing_on) {
            fill_gate_ratio_halo(data.cell_limit_ratios, geometry, m_edge_config);
        }
        if (data.invalid.max(0) != Real(0.0)) {
            std::ostringstream message;
            message.precision(17);
            message << "SBM M3 upwind_value low-order trial violates a linear or "
                    << "attached-property/canonical-reserve constraint "
                    << "(level=" << level << ", stage=" << stage
                    << ", stage_in_time=" << stage_in_time
                    << ", stage_out_time=" << stage_out_time
                    << ", chunk=" << chunk_slot << ", rank="
                    << amrex::ParallelDescriptor::MyProc() << ')';
            amrex::Abort(message.str());
        }

        for (const int bundle_index : chunk.bundle_indices) {
            const auto& group = m_bundles[static_cast<std::size_t>(bundle_index)];
            const auto& gpu_group_ref =
                device.group_entries[static_cast<std::size_t>(bundle_index)];
            AMREX_ALWAYS_ASSERT(gpu_group_ref.ratio_slot_base >= 0);
            AMREX_ALWAYS_ASSERT(gpu_group_ref.ratio_slot_count >= 0);
            AMREX_ALWAYS_ASSERT(
                gpu_group_ref.ratio_slot_base <= data.cell_limit_ratios.nComp());
            AMREX_ALWAYS_ASSERT(
                gpu_group_ref.ratio_slot_count <=
                data.cell_limit_ratios.nComp() - gpu_group_ref.ratio_slot_base);

            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                auto& limiter_field = data.face_limiter.dir(dir);
                for (amrex::MFIter mfi(limiter_field, amrex::TilingIfNotGPU());
                     mfi.isValid(); ++mfi) {
                    const amrex::Box bx = mfi.tilebox();
                    const auto ratios = data.cell_limit_ratios.const_array(mfi);
                    const auto lambda = limiter_field.array(mfi);
                    const int ratio_slot_count = gpu_group_ref.ratio_slot_count;
                    const int ratio_slot_base = gpu_group_ref.ratio_slot_base;
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(
                                               int i, int j, int k) noexcept {
                        int li = i, lj = j, lk = k;
                        if (dir == 0) {
                            --li;
                        } else if (dir == 1) {
                            --lj;
                        } else {
                            --lk;
                        }
                        Real accepted = Real(1.0);
                        for (int c = 0; c < ratio_slot_count; ++c) {
                            accepted =
                                amrex::min(accepted,
                                           ratios(li, lj, lk, ratio_slot_base + c));
                            accepted = amrex::min(
                                accepted, ratios(i, j, k, ratio_slot_base + c));
                        }
                        lambda(i, j, k, 0) = clip_to_unit(accepted);
                    });
                }
            }

            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                auto& final_face_view = data.committed_rate.dir(dir);
                const auto& lo_field = data.lo_rate.dir(dir);
                const auto& hi_field = data.hi_rate.dir(dir);
                const auto& limiter_field = data.face_limiter.dir(dir);
                for (amrex::MFIter mfi(final_face_view, amrex::TilingIfNotGPU());
                     mfi.isValid(); ++mfi) {
                    const amrex::Box bx = mfi.tilebox();
                    const auto low = lo_field.const_array(mfi);
                    const auto high = hi_field.const_array(mfi);
                    const auto lambda = limiter_field.const_array(mfi);
                    const auto accepted = final_face_view.array(mfi);
                    for (const int component : group.members) {
                        const int comp_slot =
                            index_to_slot[static_cast<std::size_t>(
                                component)];
                        AMREX_ALWAYS_ASSERT(comp_slot >= 0);
                        amrex::ParallelFor(
                            bx,
                            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                const Real alpha = lambda(i, j, k, 0);
                                accepted(i, j, k, comp_slot) =
                                    low(i, j, k, comp_slot) +
                                    alpha * (high(i, j, k, comp_slot) -
                                             low(i, j, k, comp_slot));
                            });
                    }
                }
            }

            if (parent != nullptr) {
                for (const auto* probe :
                     {parent->ghost_sampler, parent->secondary_ghost_sampler}) {
                    read_face_rates(
                        probe, stage, group.members, index_to_slot,
                        data.committed_rate, data.hi_rate, data.lo_rate,
                        data.face_limiter);
                }
            }

#ifdef ATMSIM_SBM_AMR_QUALIFICATION
            data.outflow_demand.setVal(Real(0.0));
            for (amrex::MFIter mfi(data.outflow_demand,
                                   amrex::TilingIfNotGPU());
                 mfi.isValid(); ++mfi) {
                const amrex::Box bx = mfi.tilebox();
                const auto marker = data.outflow_demand.array(mfi);
                const auto limiter_x = data.face_limiter.dir(0).const_array(mfi);
                const auto limiter_y = data.face_limiter.dir(1).const_array(mfi);
                const auto limiter_z = data.face_limiter.dir(2).const_array(mfi);
                amrex::ParallelFor(bx,
                    [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                        int active = 0;
                        active |= limiter_x(i, j, k, 0) < Real(1.0) ||
                                  limiter_x(i + 1, j, k, 0) < Real(1.0);
                        active |= limiter_y(i, j, k, 0) < Real(1.0) ||
                                  limiter_y(i, j + 1, k, 0) < Real(1.0);
                        active |= limiter_z(i, j, k, 0) < Real(1.0) ||
                                  limiter_z(i, j, k + 1, 0) < Real(1.0);
                        marker(i, j, k, 0) = active ? Real(1.0) : Real(0.0);
                    });
            }
            for (const int component : group.transport_components) {
                const int comp_slot =
                    index_to_slot[static_cast<std::size_t>(component)];
                AMREX_ALWAYS_ASSERT(comp_slot >= 0);
                for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                    const auto& hi_field = data.hi_rate.dir(dir);
                    const auto& final_face_view = data.committed_rate.dir(dir);
                    const auto& limiter_field = data.face_limiter.dir(dir);
                    for (amrex::MFIter mfi(data.outflow_demand,
                                           amrex::TilingIfNotGPU());
                         mfi.isValid(); ++mfi) {
                        const amrex::Box bx = mfi.tilebox();
                        const auto high = hi_field.const_array(mfi);
                        const auto accepted = final_face_view.const_array(mfi);
                        const auto lambda = limiter_field.const_array(mfi);
                        const auto marker = data.outflow_demand.array(mfi);
                        amrex::ParallelFor(bx,
                            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                int changed = 0;
                                for (int side = 0; side < 2; ++side) {
                                    const int fi = i + (dir == 0 && side != 0);
                                    const int fj = j + (dir == 1 && side != 0);
                                    const int fk = k + (dir == 2 && side != 0);
                                    if (lambda(fi, fj, fk, 0) < Real(1.0) &&
                                        accepted(fi, fj, fk, comp_slot) !=
                                            high(fi, fj, fk, comp_slot)) {
                                        changed = 1;
                                    }
                                }
                                if (changed != 0) marker(i, j, k, 0) = Real(2.0);
                            });
                    }
                }
            }
            const Real limit_marker = data.outflow_demand.max(0, 0);
            if (limit_marker >= Real(1.0)) {
                ++m_window_limiter_active_bundles;
            }
            if (limit_marker >= Real(2.0)) {
                m_window_limiter_changed_rate = true;
            }
#endif

            const auto& liquid_part_spec = m_state_plan.liquid_split();
            if (group.distribution_id == liquid_part_spec.distribution_id) {
                const int mass_state_index =
                    m_state_plan.mass_start(group.distribution_id) + group.bin;
                const int proj_mass_slot =
                    index_to_slot[static_cast<std::size_t>(mass_state_index)];
                const int liquid_part_index =
                    group.bin < liquid_part_spec.cloud_rain_boundary ? 0 : 1;
                for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                    MultiFab::Saxpy(data.liquid_part_rate.dir(dir), Real(1.0),
                                    data.committed_rate.dir(dir), proj_mass_slot,
                                    liquid_part_index, 1, 0);
                }
            }
        }

#ifdef ATMSIM_SBM_AMR_QUALIFICATION
        if (m_zero_flow_checks_on) {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                const auto& accepted = data.committed_rate.dir(dir);
                m_window_accepted_rate_linf = std::max(
                    m_window_accepted_rate_linf,
                    accepted.norm0(0, accepted.nComp(), amrex::IntVect(0)));
            }
        }
#endif

        if (data.iface_as_coarse &&
            !data.iface_as_coarse->fold_stage_rates(
                true, data.committed_rate, chunk.components,
                recipe.ledger_time_weight, diagnostic)) {
            amrex::Abort("SBM YA coarse-side accepted-rate accumulation: " + diagnostic);
        }
        if (data.iface_as_fine &&
            !data.iface_as_fine->fold_stage_rates(
                false, data.committed_rate, chunk.components,
                recipe.ledger_time_weight, diagnostic)) {
            amrex::Abort("SBM YA fine-side accepted-rate accumulation: " + diagnostic);
        }
        if (record_edge) {
            const MultiFab* covered = data.iface_as_coarse
                ? &data.iface_as_coarse->shadowed_coarse_mask() : nullptr;
            if (covered != nullptr &&
                (!covered->boxArray().CellEqual(data.committed_rate.dir(0).boxArray()) ||
                 covered->DistributionMap() != data.committed_rate.dir(0).DistributionMap())) {
                amrex::Abort("SBM boundary flux_tally: the covered-parent mask does not "
                             "share the level layout");
            }
            tally_boundary_flux(
                data.committed_rate,
                device.chunk_comp_count.data() + device.block_starts[chunk_slot],
                static_cast<int>(chunk.components.size()), geometry, covered,
                m_state_plan.ncomp(), data.edge_partial_sums.data(),
                data.edge_stage_ledger.back());
        }

        for (std::size_t local = 0; local < chunk.components.size(); ++local) {
            const int component = chunk.components[local];
            atmsim_ancillary::StageParams context;
            context.method = method;
            context.level = level;
            context.stage = stage;
            context.step_t_before = step_t_before;
            context.stage_in_time = stage_in_time;
            context.stage_out_time = stage_out_time;
            context.recurrence = recipe;
            context.anchor_state_view = {&data.anchor, component, step_t_before};
            context.input_state_view = {&spectrum, component, stage_in_time};
            context.target_state_view = {&data.target, component, stage_out_time};
            context.anchor_density_view = {&conserved_base, ConsDensity_comp, step_t_before};
            context.input_density_view = {&conserved_stage_in, ConsDensity_comp, stage_in_time};
            context.target_density_view = {&conserved_stage_out, ConsDensity_comp, stage_out_time};
            context.anchor_measure_view = {&data.measure, 0, step_t_before};
            context.input_measure_view = {&data.measure, 0, stage_in_time};
            context.target_measure_view = {&data.measure, 0, stage_out_time};
            context.carrier_fields = {&mean_xmom, &mean_ymom, &mean_zmom};
            atmsim_ancillary::ApplyFaceRateBlend(
                context, data.committed_rate, inv_dx, static_cast<int>(local));
        }

        if (data.bin_ledger.is_defined()) {
            for (std::size_t local = 0; local < chunk.components.size(); ++local) {
                if (!data.bin_ledger.add_weighted_component(
                        data.committed_rate, static_cast<int>(local),
                        chunk.components[local], diagnostic)) {
                    amrex::Abort("SBM M4a spectral chunk-to-flux_tally mapping: " +
                                 diagnostic);
                }
            }
        }
    }

    if (!m_state_guard->is_feasible(data.target, level, diagnostic)) {
        amrex::Abort("SBM M3 candidate rejected before commit: " + diagnostic);
    }

    if (data.bin_ledger.is_defined() &&
        !data.bin_ledger.close_stage(diagnostic)) {
        amrex::Abort("SBM M4a spectral face-flux_tally stage finish: " + diagnostic);
    }
    if (!data.liquid_part_ledger.admit_stage_rate(method, stage, step_t_before,
                                            recipe, data.liquid_part_rate,
                                            diagnostic)) {
        amrex::Abort("SBM M3 projected face-flux_tally stage sequence: " +
                     diagnostic);
    }
    MultiFab::Copy(state_registry.stage_target_storage(level), data.target, 0, 0,
                   m_state_plan.ncomp(), 0);
    const int stage_total = atmsim_ancillary::HostSchemeStageCount(method);
    const bool closes_time_step = stage + 1 == stage_total;
    if (!state_registry.commit_stage_target(level, stage_out_time,
                                          closes_time_step, diagnostic)) {
        amrex::Abort("SBM M4a accepted-state lifecycle commit: " + diagnostic);
    }
    if (record_edge) {
        const double* partial = data.edge_partial_sums.data();
        double* total = data.edge_reduced_sums.data();
        amrex::ParallelFor(edge_slot_count,
            [=] AMREX_GPU_DEVICE(int slot) noexcept {
                double sum = 0.0;
                for (int box = 0; box < edge_box_count; ++box) {
                    sum += partial[box * edge_slot_count + slot];
                }
                total[slot] = sum;
            });
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, data.edge_reduced_sums.begin(),
                         data.edge_reduced_sums.end(), data.edge_stage_ledger.begin());
        amrex::ParallelAllReduce::Sum(data.edge_stage_ledger.data(),
                                      static_cast<int>(data.edge_stage_ledger.size()),
                                      amrex::ParallelContext::CommunicatorSub());
        for (std::size_t slot = 0; slot < data.edge_step_ledger.size(); ++slot) {
            data.edge_step_ledger[slot] +=
                recipe.ledger_time_weight * data.edge_stage_ledger[slot];
        }
        data.edge_step_term_count +=
            static_cast<std::uint64_t>(data.edge_stage_ledger.back());
    }
    if (outer_faces && closes_time_step) {
        for (std::size_t slot = 0; slot < m_edge_ledger.outward.size(); ++slot) {
            m_edge_ledger.outward[slot] += data.edge_step_ledger[2 * slot];
            m_edge_ledger.magnitude_flux_sum[slot] += data.edge_step_ledger[2 * slot + 1];
        }
        m_edge_ledger.stage_term_mask += data.edge_step_term_count;
        std::fill(data.edge_step_ledger.begin(), data.edge_step_ledger.end(), 0.0);
        data.edge_step_term_count = 0;
    }
    if (data.iface_as_coarse &&
        !data.iface_as_coarse->close_stage(true, diagnostic)) {
        amrex::Abort("SBM YA coarse-side stage intake_gate: " + diagnostic);
    }
    if (data.iface_as_fine &&
        !data.iface_as_fine->close_stage(false, diagnostic)) {
        amrex::Abort("SBM YA fine-side stage intake_gate: " + diagnostic);
    }
    state_registry.fill_core_from_state(level, conserved_stage_out, cloud_state_index,
                                  rain_state_index);
    if (timed_coarse_fill) {
        AMREX_ALWAYS_ASSERT(stage >= 0 &&
                            stage < static_cast<int>(data.timing_stage_seconds.size()));
        data.timing_stage_seconds[static_cast<std::size_t>(stage)] =
            std::chrono::duration<double>(SteadyTimer::now() -
                                          timing_stage_begin).count();
        std::cout << std::setprecision(9)
                  << "SBM_AMR_PROFILE_STAGE rank="
                  << amrex::ParallelDescriptor::MyProc()
                  << " level=" << level << " stage=" << stage
                  << " ncomp=" << m_state_plan.ncomp()
                  << " stage_wall_s="
                  << data.timing_stage_seconds[static_cast<std::size_t>(stage)]
                  << std::endl;
        if (closes_time_step) {
            double stage_time_sum = 0.0;
            for (int s = 0; s < stage_total; ++s) {
                stage_time_sum += data.timing_stage_seconds[static_cast<std::size_t>(s)];
            }
            std::cout << std::setprecision(9)
                      << "SBM_AMR_PROFILE_FINE_STEP rank="
                      << amrex::ParallelDescriptor::MyProc()
                      << " level=" << level
                      << " ncomp=" << m_state_plan.ncomp()
                      << " fine_step_wall_s="
                      << std::chrono::duration<double>(
                             SteadyTimer::now() -
                             data.timing_fine_step_begin).count()
                      << " summed_stage_wall_s=" << stage_time_sum
                      << std::endl;
        }
    }
}

void
SBMSpectralDriver::destroy (const int level)
{
    AMREX_ALWAYS_ASSERT(level >= 0 &&
                        level < static_cast<int>(m_levels.size()));
    m_state_guard->release_level_flags(level);
    m_levels[static_cast<std::size_t>(level)].reset();
}

bool
SBMSpectralDriver::is_defined (const int level) const
{
    if (level < 0 || level >= static_cast<int>(m_levels.size())) {
        throw std::out_of_range("SBM transport level is outside the workspace");
    }
    return static_cast<bool>(m_levels[static_cast<std::size_t>(level)]);
}

bool
SBMSpectralDriver::is_measure_built (const int level) const
{
    if (!is_defined(level)) {
        return false;
    }
    return m_levels[static_cast<std::size_t>(level)]->measure_built;
}

SBMStateValidator& SBMSpectralDriver::intake_gate () noexcept
{
    return *m_state_guard;
}

const MultiFab&
SBMSpectralDriver::level_cell_measure (const int level) const
{
    if (!is_defined(level)) {
        throw std::logic_error("SBM transport level is not defined");
    }
    const auto& data = *m_levels[static_cast<std::size_t>(level)];
    if (!data.measure_built) {
        throw std::logic_error("SBM static measure is not ready");
    }
    return data.measure;
}

const atmsim_ancillary::StepFluxAccumulator&
SBMSpectralDriver::liquid_part_ledger (const int level) const
{
    if (!is_defined(level)) {
        throw std::logic_error("SBM transport level is not defined");
    }
    return m_levels[static_cast<std::size_t>(level)]->liquid_part_ledger;
}

const atmsim_ancillary::StepFluxAccumulator&
SBMSpectralDriver::finished_flux_ledger (const int level) const
{
    if (!is_defined(level)) {
        throw std::logic_error("SBM transport level is not defined");
    }
    const auto& flux_tally = m_levels[static_cast<std::size_t>(level)]->bin_ledger;
    if (!flux_tally.is_defined()) {
        throw std::logic_error(
            "completed spectral transfer is available only on AMR-capable transport instances");
    }
    if (!flux_tally.step_finished()) {
        throw std::logic_error(
            "spectral transfer is available only after a complete host step");
    }
    return flux_tally;
}

}
