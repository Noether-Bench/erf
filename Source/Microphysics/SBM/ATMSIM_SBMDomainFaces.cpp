#include "ATMSIM_SBMDomainFaces.H"
#include "ATMSIM_SBMPortableSignature.H"
#include "ATMSIM_SBMConstraintBundles.H"
#include "ATMSIM_SBMFixtureValidation.H"

#include <cmath>
#include <locale>
#include <sstream>
#include <utility>

namespace atmsim_sbm {

namespace {

constexpr std::array<int, domain_face_count> face_output_order{0, 3, 1, 4, 2, 5};

}

bool
SBMDomainFaceConfig::all_periodic () const noexcept
{
    for (const auto face_class : kind) {
        if (face_class != AdvectionFaceCondition::Periodic) return false;
    }
    return true;
}

bool
SBMDomainFaceConfig::periodic_along (const int dir) const noexcept
{
    return kind[static_cast<std::size_t>(dir)] == AdvectionFaceCondition::Periodic &&
           kind[static_cast<std::size_t>(dir + AMREX_SPACEDIM)] ==
               AdvectionFaceCondition::Periodic;
}

bool
SBMDomainFaceConfig::has_open_face () const noexcept
{
    for (const auto face_class : kind) {
        if (face_class != AdvectionFaceCondition::Periodic &&
            face_class != AdvectionFaceCondition::SolidWall) {
            return true;
        }
    }
    return false;
}

std::string
SBMDomainFaceConfig::identity () const
{
    if (all_periodic()) return "boundary=triply-periodic-v1";
    std::ostringstream line;
    line << "boundary=physical-faces-v1";
    for (const int face : face_output_order) {
        const auto face_class = kind[static_cast<std::size_t>(face)];
        line << ';' << face_label(face) << '=' << face_class_name(face_class);
        if (face_class == AdvectionFaceCondition::ImposedInflow) {
            line << '[';
            const auto& values = inflow_heights[static_cast<std::size_t>(face)];
            for (std::size_t n = 0; n < values.size(); ++n) {
                line << (n == 0 ? "" : ",") << portable_real(values[n]);
            }
            line << ']';
        }
    }
    return line.str();
}

const char*
face_label (const int face) noexcept
{
    static constexpr const char* names[domain_face_count] =
        {"xlo", "ylo", "zlo", "xhi", "yhi", "zhi"};
    return face >= 0 && face < domain_face_count ? names[face] : "unknown";
}

const char*
face_class_name (const AdvectionFaceCondition kind) noexcept
{
    switch (kind) {
    case AdvectionFaceCondition::Periodic: return "periodic";
    case AdvectionFaceCondition::SolidWall: return "wall";
    case AdvectionFaceCondition::OpenOutflow: return "outflow";
    case AdvectionFaceCondition::ImposedInflow: return "inflow";
    }
    return "unknown";
}

const char*
diffusion_face_class_name (const atmsim_ancillary::FaceBoundaryType kind) noexcept
{
    switch (kind) {
    case atmsim_ancillary::FaceBoundaryType::Closed: return "closed";
    case atmsim_ancillary::FaceBoundaryType::Dirichlet: return "dirichlet";
    case atmsim_ancillary::FaceBoundaryType::DirichletIfInflow: return "dirichlet-where-inward";
    }
    return "unknown";
}

atmsim_ancillary::FaceBoundaryType
map_atmsim_diffusion (const ATMSIM_BC bc) noexcept
{
    if (bc == ATMSIM_BC::inflow) { return atmsim_ancillary::FaceBoundaryType::Dirichlet; }
    if (bc == ATMSIM_BC::throughflow) {
        return atmsim_ancillary::FaceBoundaryType::DirichletIfInflow;
    }
    return atmsim_ancillary::FaceBoundaryType::Closed;
}

bool
map_atmsim_boundary (const ATMSIM_BC bc, AdvectionFaceCondition& kind, std::string& reason)
{
    reason.clear();
    switch (bc) {
    case ATMSIM_BC::periodic:
        kind = AdvectionFaceCondition::Periodic;
        return true;
    case ATMSIM_BC::inviscid_wall:
    case ATMSIM_BC::viscous_wall:
    case ATMSIM_BC::sfc_layer:
        kind = AdvectionFaceCondition::SolidWall;
        return true;
    case ATMSIM_BC::symmetry:
        reason = "ATMSIM does not hold the normal dry-air carrier_fields of a symmetry face "
                 "at zero, so it is not an impermeable spectral wall";
        return false;
    case ATMSIM_BC::outflow:
    case ATMSIM_BC::high_order_outflow:
        kind = AdvectionFaceCondition::OpenOutflow;
        return true;
    case ATMSIM_BC::inflow:
    case ATMSIM_BC::throughflow:
        kind = AdvectionFaceCondition::ImposedInflow;
        return true;
    case ATMSIM_BC::open:
        reason = "open boundaries advect with a characteristic scheme that the "
                 "spectral transport does not share";
        return false;
    case ATMSIM_BC::undefined:
        break;
    }
    reason = "the boundary type is undefined";
    return false;
}

bool
check_inflow_profile (const SBMSchema& layout,
                       const std::vector<amrex::Real>& z,
                       std::string& reason)
{
    reason.clear();
    if (z.size() != static_cast<std::size_t>(layout.ncomp())) {
        reason = "it has " + std::to_string(z.size()) + " values but the SBM layout has " +
                 std::to_string(layout.ncomp()) + " components";
        return false;
    }
    for (std::size_t n = 0; n < z.size(); ++n) {
        if (!std::isfinite(z[n]) || z[n] < amrex::Real(0.0)) {
            reason = "component " + std::to_string(n) + " is not finite and nonnegative";
            return false;
        }
    }
    const auto well_formed_report = check_state_conformance(layout, z);
    if (!well_formed_report.canonical) {
        reason = "spectral_group " + std::to_string(well_formed_report.distribution_id) + " bin " +
                 std::to_string(well_formed_report.bin) +
                 " is not canonical for its spectral representation";
        return false;
    }
    for (const auto& group : make_constraint_bundles(layout)) {
        std::string violated_constraint;
        if (!group.is_feasible(z, nullptr, &violated_constraint)) {
            reason = "spectral_group " + std::to_string(group.distribution_id) + " bin " +
                     std::to_string(group.bin) + " (" + group.meaning_key +
                     ") fails " + violated_constraint;
            return false;
        }
    }
    return true;
}

void
SBMBoundaryBudget::reset (const int components)
{
    ncomp = components;
    outward.assign(static_cast<std::size_t>(domain_face_count * components), 0.0);
    magnitude_flux_sum.assign(static_cast<std::size_t>(domain_face_count * components), 0.0);
    stage_term_mask = 0;
}

double
SBMBoundaryBudget::total_outflow (const int component) const
{
    double total = 0.0;
    for (int face = 0; face < domain_face_count; ++face) {
        total += outward[static_cast<std::size_t>(face * ncomp + component)];
    }
    return total;
}

double
SBMBoundaryBudget::total_throughput (const int component) const
{
    double total = 0.0;
    for (int face = 0; face < domain_face_count; ++face) {
        total += magnitude_flux_sum[static_cast<std::size_t>(face * ncomp + component)];
    }
    return total;
}

std::string
SBMBoundaryBudget::serialize () const
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << "ATMSIM-SBM-BOUNDARY-LEDGER-v1\n"
         << "ncomp=" << ncomp << '\n'
         << "stage_term_mask=" << stage_term_mask << '\n';
    for (int face = 0; face < domain_face_count; ++face) {
        for (int component = 0; component < ncomp; ++component) {
            const auto index = static_cast<std::size_t>(face * ncomp + component);
            text << face_label(face) << ' ' << component << ' '
                 << portable_decimal(outward[index]) << ' '
                 << portable_decimal(magnitude_flux_sum[index]) << '\n';
        }
    }
    return text.str();
}

bool
SBMBoundaryBudget::parse (const std::string& text, const int components,
                          SBMBoundaryBudget& flux_tally, std::string& reason)
{
    reason.clear();
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    std::string header;
    std::string component_count_line;
    std::string stage_mask_line;
    if (!std::getline(input, header) || header != "ATMSIM-SBM-BOUNDARY-LEDGER-v1" ||
        !std::getline(input, component_count_line) ||
        component_count_line != "ncomp=" + std::to_string(components) ||
        !std::getline(input, stage_mask_line) ||
        stage_mask_line.rfind("stage_term_mask=", 0) != 0) {
        reason = "the boundary flux_tally header does not match the active layout";
        return false;
    }
    SBMBoundaryBudget parsed;
    parsed.reset(components);
    std::istringstream terms(stage_mask_line.substr(std::string("stage_term_mask=").size()));
    terms.imbue(std::locale::classic());
    if (!(terms >> parsed.stage_term_mask)) {
        reason = "the boundary flux_tally operation count is unreadable";
        return false;
    }
    for (int face = 0; face < domain_face_count; ++face) {
        for (int component = 0; component < components; ++component) {
            std::string name;
            int index = -1;
            double outward_amount = 0.0;
            double gross_amount = 0.0;
            if (!(input >> name >> index >> outward_amount >> gross_amount) ||
                name != face_label(face) || index != component ||
                !std::isfinite(outward_amount) || !std::isfinite(gross_amount) ||
                gross_amount < 0.0) {
                reason = "the boundary flux_tally entry for " + std::string(face_label(face)) +
                         " component " + std::to_string(component) + " is invalid";
                return false;
            }
            const auto slot = static_cast<std::size_t>(face * components + component);
            parsed.outward[slot] = outward_amount;
            parsed.magnitude_flux_sum[slot] = gross_amount;
        }
    }
    std::string trailing;
    if (input >> trailing) {
        reason = "the boundary flux_tally has trailing data";
        return false;
    }
    flux_tally = std::move(parsed);
    return true;
}

}
