#include "ATMSIM_AncillaryDiffusion.H"

#include <AMReX_Math.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

#include <cmath>

namespace atmsim_ancillary {
namespace {

using amrex::Array4;
using amrex::Box;
using amrex::MultiFab;
using amrex::Real;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
on_domain_face (const int index, const int lo, const int hi, const bool periodic) noexcept
{
    return !periodic && (index == lo || index == hi + 1);
}

int count_bad_coefficient_reads (const amrex::Geometry& geom,
                                     const DiffusionCoefficientSet& coefficients,
                                     const MultiFab& density,
                                     const int density_index,
                                     const MultiFab* turbulent_diffusivity,
                                     const DiffusionBoundarySpec& boundary,
                                     const bool k_face_uses_horiz)
{
    const Box& domain = geom.Domain();
    const bool use_turbulence = coefficients.mode.include_eddy;
    const bool mol_by_density = coefficients.mode.diffusivity_is_kinematic;
    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<int> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (amrex::MFIter mfi(density, false); mfi.isValid(); ++mfi) {
        const auto rho = density.const_array(mfi);
        const auto mu = use_turbulence ? turbulent_diffusivity->const_array(mfi)
                                 : Array4<const Real>{};
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            Box read = amrex::grow(mfi.validbox(), dir, 1);
            if (!geom.isPeriodic(dir)) {
                if (boundary.kind[static_cast<std::size_t>(dir)] == FaceBoundaryType::Closed) {
                    read.setSmall(dir, amrex::max(read.smallEnd(dir), domain.smallEnd(dir)));
                }
                if (boundary.kind[static_cast<std::size_t>(dir + AMREX_SPACEDIM)] ==
                    FaceBoundaryType::Closed) {
                    read.setBig(dir, amrex::min(read.bigEnd(dir), domain.bigEnd(dir)));
                }
            }
            const int turbulent_comp = dir < 2 ? coefficients.horizontal.eddy_horiz_index
                                          : coefficients.vertical.eddy_vertical_comp;
            const int partner_comp = dir == 2 && k_face_uses_horiz
                                        ? coefficients.horizontal.eddy_horiz_index : turbulent_comp;
            const int density_comp = density_index;
            reduce_op.eval(read, reduce_data,
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple {
                    int bad = 0;
                    if (use_turbulence) {
                        const Real value = mu(i, j, k, turbulent_comp);
                        const Real second = mu(i, j, k, partner_comp);
                        if (!(amrex::Math::isfinite(value) && value >= Real(0.0)) ||
                            !(amrex::Math::isfinite(second) && second >= Real(0.0))) {
                            bad = 1;
                        }
                    }
                    if (mol_by_density) {
                        const Real value = rho(i, j, k, density_comp);
                        if (!(amrex::Math::isfinite(value) && value > Real(0.0))) { bad = 1; }
                    }
                    return {bad};
                });
        }
    }
    int count = amrex::get<0>(reduce_data.value(reduce_op));
    amrex::ParallelAllReduce::Sum(count, amrex::ParallelContext::CommunicatorSub());
    return count;
}

int count_bad_terrain_metric_reads (const amrex::Geometry& geom,
                                        const DiffusionMetricFields& metrics,
                                        const FaceConductanceField& face_transfer_coef)
{
    const Box& domain = geom.Domain();
    const int first_interior_k = domain.smallEnd(2) + 1;
    const int last_k_index = domain.bigEnd(2);
    const auto inv_cell_size = geom.InvCellSizeArray();
    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<int> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (int dir = 0; dir < 2; ++dir) {
        const MultiFab& area = dir == 0 ? *metrics.ax : *metrics.ay;
        for (amrex::MFIter mfi(face_transfer_coef.dir(dir), false); mfi.isValid(); ++mfi) {
            const auto a = area.const_array(mfi);
            reduce_op.eval(mfi.validbox(), reduce_data,
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple {
                    const Real value = a(i, j, k);
                    return {amrex::Math::isfinite(value) && value > Real(0.0) ? 0 : 1};
                });
        }
    }
    for (amrex::MFIter mfi(face_transfer_coef.dir(2), false); mfi.isValid(); ++mfi) {
        Box faces = mfi.validbox();
        faces.setSmall(2, amrex::max(faces.smallEnd(2), first_interior_k));
        faces.setBig(2, amrex::min(faces.bigEnd(2), last_k_index));
        if (!faces.ok()) { continue; }
        const auto z_node_heights = metrics.z_node_heights->const_array(mfi);
        const auto mx = metrics.mf_scale_x->const_array(mfi);
        const auto my = metrics.mf_scale_y->const_array(mfi);
        reduce_op.eval(faces, reduce_data,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple {
                const Real face_detj = Compute_scale_zeta_AtKface(i, j, k, inv_cell_size, z_node_heights);
                const Real h_xi = Compute_scale_xi_AtKface(i, j, k, inv_cell_size, z_node_heights);
                const Real h_eta = Compute_scale_eta_AtKface(i, j, k, inv_cell_size, z_node_heights);
                const Real metric_x = mx(i, j, 0);
                const Real metric_y = my(i, j, 0);
                const bool ok = amrex::Math::isfinite(face_detj) && face_detj > Real(0.0) &&
                                amrex::Math::isfinite(h_xi) && amrex::Math::isfinite(h_eta) &&
                                amrex::Math::isfinite(metric_x) && metric_x > Real(0.0) &&
                                amrex::Math::isfinite(metric_y) && metric_y > Real(0.0);
                return {ok ? 0 : 1};
            });
    }
    int count = amrex::get<0>(reduce_data.value(reduce_op));
    amrex::ParallelAllReduce::Sum(count, amrex::ParallelContext::CommunicatorSub());
    return count;
}

template <bool ScaleMolByDensity, bool IncludeTurbulence>
void fill_conductance (FaceConductanceField& face_transfer_coef,
                            const amrex::Geometry& geom,
                            const DiffusionMetricFields& metrics,
                            const DiffusionCoefficientSet& coefficients,
                            const MultiFab& density,
                            const int density_index,
                            const MultiFab* turbulent_diffusivity,
                            const DiffusionBoundarySpec& boundary)
{
    const Box& domain = geom.Domain();
    const auto dom_lo = amrex::lbound(domain);
    const auto dom_hi = amrex::ubound(domain);
    const auto inv_cell_size = geom.InvCellSizeArray();
    const bool periodic_x = geom.isPeriodic(0);
    const bool cyclic_y = geom.isPeriodic(1);
    const bool wraps_z = geom.isPeriodic(2);
    const bool stretched = metrics.mesh == DiffusionGrid::GradedSpacing;
    const bool terrain = metrics.mesh == DiffusionGrid::VaryingSpacing;
    const bool uses_side_areas = stretched || terrain;
    const Real* dz = metrics.stretch_dz_ptr;
    const auto horizontal = coefficients.horizontal;
    const auto vertical = coefficients.vertical;
    const int density_comp = density_index;
    const auto kind = boundary.kind;
    const auto carrier_view = [&] (const int dir, const amrex::MFIter& mfi) {
        const MultiFab* carrier_fields = boundary.carrier_fields[static_cast<std::size_t>(dir)];
        return carrier_fields != nullptr ? carrier_fields->const_array(mfi) : Array4<const Real>{};
    };

    auto& cond_x_face = face_transfer_coef.dir(0);
    for (amrex::MFIter mfi(cond_x_face, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto rho = density.const_array(mfi);
        const auto mu = IncludeTurbulence ? turbulent_diffusivity->const_array(mfi)
                                      : Array4<const Real>{};
        const auto metric_num = metrics.mapfac_ux->const_array(mfi);
        const auto metric_den = metrics.mf_u_yface->const_array(mfi);
        const auto area = uses_side_areas ? metrics.ax->const_array(mfi) : Array4<const Real>{};
        const auto carrier_fields = carrier_view(0, mfi);
        const auto boundary_type_lo = kind[0];
        const auto boundary_type_hi = kind[AMREX_SPACEDIM];
        const auto tx = cond_x_face.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real inv_mesh_step = inv_cell_size[0];
            if (on_domain_face(i, dom_lo.x, dom_hi.x, periodic_x)) {
                if (!DomainFaceAllowsFlux(i == dom_lo.x, boundary_type_lo, boundary_type_hi, carrier_fields, i, j, k)) {
                    tx(i, j, k, 0) = Real(0.0);
                    return;
                }
                inv_mesh_step = Real(2.0) * inv_cell_size[0];
            }
            const Real coeff = ScalarFaceCoefficient<
                ScaleMolByDensity, IncludeTurbulence>(
                rho, density_comp, mu, horizontal, i, j, k, 1, 0, 0, horizontal.eddy_horiz_index);
            tx(i, j, k, 0) = ScalarHorizontalFaceFlux(
                coeff * inv_mesh_step * metric_num(i, j, 0) / metric_den(i, j, 0),
                uses_side_areas ? area(i, j, k) : Real(1.0));
        });
    }

    auto& cond_y_face = face_transfer_coef.dir(1);
    for (amrex::MFIter mfi(cond_y_face, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto rho = density.const_array(mfi);
        const auto mu = IncludeTurbulence ? turbulent_diffusivity->const_array(mfi)
                                      : Array4<const Real>{};
        const auto metric_num = metrics.mapfac_vy->const_array(mfi);
        const auto metric_den = metrics.mf_v_xface->const_array(mfi);
        const auto area = uses_side_areas ? metrics.ay->const_array(mfi) : Array4<const Real>{};
        const auto carrier_fields = carrier_view(1, mfi);
        const auto boundary_type_lo = kind[1];
        const auto boundary_type_hi = kind[1 + AMREX_SPACEDIM];
        const auto ty = cond_y_face.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real inv_mesh_step = inv_cell_size[1];
            if (on_domain_face(j, dom_lo.y, dom_hi.y, cyclic_y)) {
                if (!DomainFaceAllowsFlux(j == dom_lo.y, boundary_type_lo, boundary_type_hi, carrier_fields, i, j, k)) {
                    ty(i, j, k, 0) = Real(0.0);
                    return;
                }
                inv_mesh_step = Real(2.0) * inv_cell_size[1];
            }
            const Real coeff = ScalarFaceCoefficient<
                ScaleMolByDensity, IncludeTurbulence>(
                rho, density_comp, mu, horizontal, i, j, k, 0, 1, 0, horizontal.eddy_horiz_index);
            ty(i, j, k, 0) = ScalarHorizontalFaceFlux(
                coeff * inv_mesh_step * metric_num(i, j, 0) / metric_den(i, j, 0),
                uses_side_areas ? area(i, j, k) : Real(1.0));
        });
    }

    auto& cond_z_face = face_transfer_coef.dir(2);
    for (amrex::MFIter mfi(cond_z_face, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto rho = density.const_array(mfi);
        const auto mu = IncludeTurbulence ? turbulent_diffusivity->const_array(mfi)
                                      : Array4<const Real>{};
        const auto mx = metrics.mf_scale_x->const_array(mfi);
        const auto my = metrics.mf_scale_y->const_array(mfi);
        const auto z_node_heights = terrain ? metrics.z_node_heights->const_array(mfi) : Array4<const Real>{};
        const auto carrier_fields = carrier_view(2, mfi);
        const auto boundary_type_lo = kind[2];
        const auto boundary_type_hi = kind[2 + AMREX_SPACEDIM];
        const auto tz = cond_z_face.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            Real inv_mesh_step;
            if (on_domain_face(k, dom_lo.z, dom_hi.z, wraps_z)) {
                const bool low = k == dom_lo.z;
                if (!DomainFaceAllowsFlux(low, boundary_type_lo, boundary_type_hi, carrier_fields, i, j, k)) {
                    tz(i, j, k, 0) = Real(0.0);
                    return;
                }
                inv_mesh_step = stretched ? Real(2.0) / dz[low ? k : k - 1]
                                        : Real(2.0) * inv_cell_size[2];
            } else if (terrain) {
                inv_mesh_step = inv_cell_size[2] / Compute_scale_zeta_AtKface(i, j, k, inv_cell_size, z_node_heights);
            } else {
                inv_mesh_step = stretched ? Real(2.0) / (dz[k] + dz[k - 1]) : inv_cell_size[2];
            }
            Real coeff = ScalarFaceCoefficient<
                ScaleMolByDensity, IncludeTurbulence>(
                rho, density_comp, mu, vertical, i, j, k, 0, 0, 1, vertical.eddy_vertical_comp);
            if (terrain) {
                const Real slope_x = mx(i, j, 0) * Compute_scale_xi_AtKface(i, j, k, inv_cell_size, z_node_heights);
                const Real slope_y = my(i, j, 0) * Compute_scale_eta_AtKface(i, j, k, inv_cell_size, z_node_heights);
                coeff += ScalarFaceCoefficient<
                             ScaleMolByDensity, IncludeTurbulence>(
                             rho, density_comp, mu, horizontal, i, j, k, 0, 0, 1,
                             horizontal.eddy_horiz_index) *
                         (slope_x * slope_x + slope_y * slope_y);
            }
            tz(i, j, k, 0) = ScalarDiffusionScaledVerticalFlux(
                coeff * inv_mesh_step, mx(i, j, 0), my(i, j, 0));
        });
    }
}

bool faces_share_layout (const MultiFab& face, const MultiFab* field)
{
    return field != nullptr && field->boxArray() == face.boxArray() &&
           field->DistributionMap() == face.DistributionMap();
}

}

bool MakeDiffusionConductance (
    FaceConductanceField& face_transfer_coef,
    const amrex::Geometry& geom,
    const DiffusionMetricFields& metrics,
    const DiffusionCoefficientSet& coefficients,
    const MultiFab& density,
    const int density_index,
    const MultiFab* turbulent_diffusivity,
    std::string& diagnostic)
{
    return MakeDiffusionConductance(
        face_transfer_coef, geom, metrics, coefficients, density, density_index,
        turbulent_diffusivity, DiffusionBoundarySpec{}, diagnostic);
}

bool MakeDiffusionConductance (
    FaceConductanceField& face_transfer_coef,
    const amrex::Geometry& geom,
    const DiffusionMetricFields& metrics,
    const DiffusionCoefficientSet& coefficients,
    const MultiFab& density,
    const int density_index,
    const MultiFab* turbulent_diffusivity,
    const DiffusionBoundarySpec& boundary,
    std::string& diagnostic)
{
    diagnostic.clear();
    if (AMREX_SPACEDIM != 3 || !face_transfer_coef.is_defined() ||
        face_transfer_coef.nComp() != 1 ||
        !FaceLayoutMatchesCells(face_transfer_coef, density)) {
        diagnostic = "diffusion face_transfer_coef requires three dimensions, one "
                     "component, and faces matching the density layout";
        return false;
    }
    if (density_index < 0 || density_index >= density.nComp() ||
        !density.nGrowVect().allGE(amrex::IntVect(1))) {
        diagnostic = "diffusion face_transfer_coef requires a valid density component "
                     "with at least one ghost cell";
        return false;
    }
    for (const Real value : {coefficients.horizontal.base_diffusivity,
                             coefficients.vertical.base_diffusivity}) {
        if (!(std::isfinite(value) && value >= Real(0.0))) {
            diagnostic = "diffusion molecular coefficients must be finite and nonnegative";
            return false;
        }
    }
    if (coefficients.mode.include_eddy) {
        if (turbulent_diffusivity == nullptr || !SameBoxLayout(*turbulent_diffusivity, density) ||
            !turbulent_diffusivity->nGrowVect().allGE(amrex::IntVect(1))) {
            diagnostic = "diffusion with turbulent coefficients requires the host eddy "
                         "soil_vapor_diffusivity on the density layout with at least one ghost cell";
            return false;
        }
        for (const int comp : {coefficients.horizontal.eddy_horiz_index,
                               coefficients.vertical.eddy_vertical_comp}) {
            if (comp < 0 || comp >= turbulent_diffusivity->nComp()) {
                diagnostic = "diffusion eddy coefficient component is out of range";
                return false;
            }
        }
    }
    const auto& tx = face_transfer_coef.dir(0);
    const auto& ty = face_transfer_coef.dir(1);
    const auto& tz = face_transfer_coef.dir(2);
    if (metrics.mapfac_ux == nullptr || metrics.mf_u_yface == nullptr ||
        metrics.mf_v_xface == nullptr || metrics.mapfac_vy == nullptr ||
        metrics.mf_scale_x == nullptr || metrics.mf_scale_y == nullptr ||
        !SameHorizontalBoxes(tx, *metrics.mapfac_ux) || !SameHorizontalBoxes(tx, *metrics.mf_u_yface) ||
        !SameHorizontalBoxes(ty, *metrics.mf_v_xface) || !SameHorizontalBoxes(ty, *metrics.mapfac_vy) ||
        !SameHorizontalBoxes(tz, *metrics.mf_scale_x) || !SameHorizontalBoxes(tz, *metrics.mf_scale_y)) {
        diagnostic = "diffusion face_transfer_coef requires ATMSIM's staggered k=0 map factors";
        return false;
    }
    if (metrics.mesh == DiffusionGrid::GradedSpacing) {
        if (!faces_share_layout(tx, metrics.ax) || !faces_share_layout(ty, metrics.ay) ||
            metrics.stretch_dz_ptr == nullptr) {
            diagnostic = "stretched diffusion face_transfer_coef requires ax, ay and the "
                         "stretched vertical spacing";
            return false;
        }
        if (geom.isPeriodic(2)) {
            diagnostic = "stretched diffusion face_transfer_coef has no cell-center spacing "
                         "across a periodic z face";
            return false;
        }
    }
    const bool terrain = metrics.mesh == DiffusionGrid::VaryingSpacing;
    if (terrain) {
        if (!faces_share_layout(tx, metrics.ax) || !faces_share_layout(ty, metrics.ay) ||
            metrics.z_node_heights == nullptr ||
            metrics.z_node_heights->boxArray() != amrex::convert(density.boxArray(), amrex::IntVect(1)) ||
            metrics.z_node_heights->DistributionMap() != density.DistributionMap() ||
            metrics.z_node_heights->nGrowVect()[2] < 1) {
            diagnostic = "terrain-fitted diffusion face_transfer_coef requires ax, ay and "
                         "ATMSIM's nodal heights with at least one ghost node in z";
            return false;
        }
        if (geom.isPeriodic(2) ||
            boundary.kind[2] != FaceBoundaryType::Closed ||
            boundary.kind[2 + AMREX_SPACEDIM] != FaceBoundaryType::Closed) {
            diagnostic = "terrain-fitted diffusion face_transfer_coef requires closed bottom "
                         "and top faces";
            return false;
        }
        const int invalid = count_bad_terrain_metric_reads(geom, metrics, face_transfer_coef);
        if (invalid != 0) {
            diagnostic = "terrain-fitted diffusion requires finite, positive side areas, "
                         "k-face Jacobians and map factors, and finite slopes, on every face "
                         "(" + std::to_string(invalid) + " invalid samples)";
            return false;
        }
    }

    for (int face = 0; face < 2 * AMREX_SPACEDIM; ++face) {
        const int dir = face % AMREX_SPACEDIM;
        if (geom.isPeriodic(dir) ||
            boundary.kind[static_cast<std::size_t>(face)] !=
                FaceBoundaryType::DirichletIfInflow) {
            continue;
        }
        const auto& conductance_face = face_transfer_coef.dir(dir);
        if (!faces_share_layout(conductance_face, boundary.carrier_fields[static_cast<std::size_t>(dir)])) {
            diagnostic = "a diffusion face open only where the carrier_fields is inward requires "
                         "the dry-air carrier_fields on the face_transfer_coef's face layout";
            return false;
        }
    }

    const int invalid = count_bad_coefficient_reads(
        geom, coefficients, density, density_index, turbulent_diffusivity, boundary, terrain);
    if (invalid != 0) {
        diagnostic = "diffusion coefficients must be finite and nonnegative, and densities "
                     "finite and positive, in every cell a face reads (" +
                     std::to_string(invalid) + " invalid reads)";
        return false;
    }

    const auto& mode = coefficients.mode;
    if (mode.diffusivity_is_kinematic) {
        if (!(mode.include_eddy)) {
            fill_conductance<true, false>(face_transfer_coef, geom, metrics, coefficients,
                                               density, density_index, turbulent_diffusivity,
                                               boundary);
        } else {
            fill_conductance<true, true>(face_transfer_coef, geom, metrics, coefficients,
                                              density, density_index, turbulent_diffusivity,
                                              boundary);
        }
    } else if (!(mode.include_eddy)) {
        fill_conductance<false, false>(face_transfer_coef, geom, metrics, coefficients,
                                            density, density_index, turbulent_diffusivity,
                                            boundary);
    } else {
        fill_conductance<false, true>(face_transfer_coef, geom, metrics, coefficients,
                                           density, density_index, turbulent_diffusivity,
                                           boundary);
    }

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const auto& face = face_transfer_coef.dir(dir);
        if (!face.is_finite(0, 1, 0) || face.min(0) < Real(0.0)) {
            diagnostic = "diffusion face_transfer_coef is nonfinite or negative; check the "
                         "map factors, face areas and vertical spacing";
            return false;
        }
    }
    return true;
}

bool MakeLowOrderDiffusionRate (
    FaceFluxRate& rate,
    const FaceConductanceField& face_transfer_coef,
    const amrex::Geometry& geom,
    const MultiFab& intensive,
    const std::vector<int>& components,
    std::string& diagnostic)
{
    diagnostic.clear();
    if (!rate.is_defined() || !face_transfer_coef.is_defined() ||
        face_transfer_coef.nComp() != 1 ||
        static_cast<int>(components.size()) > rate.nComp() ||
        !SameFaceLayout(rate, face_transfer_coef) ||
        !FaceLayoutMatchesCells(face_transfer_coef, intensive) ||
        !intensive.nGrowVect().allGE(amrex::IntVect(1))) {
        diagnostic = "low-order diffusion rates require matching face layouts, enough "
                     "rate slots, and an intensive field with at least one ghost cell";
        return false;
    }
    for (const int comp : components) {
        if (comp < 0 || comp >= intensive.nComp()) {
            diagnostic = "low-order diffusion component is out of range";
            return false;
        }
    }

    const Box& domain = geom.Domain();
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const int lo = domain.smallEnd(dir);
        const int hi = domain.bigEnd(dir);
        const bool periodic = geom.isPeriodic(dir);
        const amrex::IntVect shift = amrex::IntVect::TheDimensionVector(dir);
        auto& face = rate.dir(dir);
        for (amrex::MFIter mfi(face, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box bx = mfi.tilebox();
            const auto t = face_transfer_coef.dir(dir).const_array(mfi);
            const auto z = intensive.const_array(mfi);
            const auto out = face.array(mfi);
            for (std::size_t local = 0; local < components.size(); ++local) {
                const int slot = static_cast<int>(local);
                const int comp = components[local];
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    const amrex::IntVect cell(AMREX_D_DECL(i, j, k));
                    if (on_domain_face(cell[dir], lo, hi, periodic) &&
                        t(i, j, k, 0) == Real(0.0)) {
                        out(i, j, k, slot) = Real(0.0);
                        return;
                    }
                    out(i, j, k, slot) =
                        -t(i, j, k, 0) * (z(cell, comp) - z(cell - shift, comp));
                });
            }
        }
    }
    const int slot_count = static_cast<int>(components.size());
    for (int dir = 0; dir < AMREX_SPACEDIM && slot_count > 0; ++dir) {
        if (!rate.dir(dir).is_finite(0, slot_count, 0)) {
            diagnostic = "low-order diffusion rates are nonfinite; check the intensive field, "
                         "including the ghost cells read across periodic and open faces";
            return false;
        }
    }
    return true;
}

bool ComputeMaxCombinedOutflowRate (
    const FaceFluxRate& carrier_fields,
    const FaceConductanceField& face_transfer_coef,
    const MultiFab& measure,
    const MultiFab& conserved,
    const int density_index,
    const amrex::GpuArray<Real, AMREX_SPACEDIM>& inv_cell_size,
    Real& peak_rate,
    std::string& diagnostic)
{
    diagnostic.clear();
    peak_rate = Real(0.0);
    if (!carrier_fields.is_defined() || carrier_fields.nComp() != 1 ||
        !face_transfer_coef.is_defined() || face_transfer_coef.nComp() != 1 ||
        !FaceLayoutMatchesCells(carrier_fields, measure) ||
        !SameFaceLayout(carrier_fields, face_transfer_coef) ||
        !SameBoxLayout(measure, conserved) || measure.nComp() < 1) {
        diagnostic = "combined upwind_value-rate reduction received incompatible cell or face layouts";
        return false;
    }
    if (!CheckPositiveFiniteComponent(measure, 0, diagnostic)) { return false; }
    if (!CheckPositiveFiniteComponent(conserved, density_index, diagnostic)) {
        return false;
    }

    MultiFab cell_outgoing_rate(measure.boxArray(), measure.DistributionMap(), 1, 0);
    for (amrex::MFIter mfi(cell_outgoing_rate, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto fx = carrier_fields.dir(0).const_array(mfi);
        const auto fy = carrier_fields.dir(1).const_array(mfi);
        const auto fz = carrier_fields.dir(2).const_array(mfi);
        const auto tx = face_transfer_coef.dir(0).const_array(mfi);
        const auto ty = face_transfer_coef.dir(1).const_array(mfi);
        const auto tz = face_transfer_coef.dir(2).const_array(mfi);
        const auto omega = measure.const_array(mfi);
        const auto rho = conserved.const_array(mfi);
        const auto out = cell_outgoing_rate.array(mfi);
        const int density_comp = density_index;
        const auto inv = inv_cell_size;
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            out(i, j, k, 0) = CombinedOutflowDemandRate(
                fx(i + 1, j, k, 0), fx(i, j, k, 0),
                fy(i, j + 1, k, 0), fy(i, j, k, 0),
                fz(i, j, k + 1, 0), fz(i, j, k, 0),
                tx(i + 1, j, k, 0), tx(i, j, k, 0),
                ty(i, j + 1, k, 0), ty(i, j, k, 0),
                tz(i, j, k + 1, 0), tz(i, j, k, 0),
                omega(i, j, k, 0), rho(i, j, k, density_comp), inv);
        });
    }
    peak_rate = cell_outgoing_rate.max(0);
    if (!std::isfinite(peak_rate) || peak_rate < Real(0.0)) {
        diagnostic = "combined upwind_value outgoing-rate maximum is nonfinite or negative";
        return false;
    }
    return true;
}

}
