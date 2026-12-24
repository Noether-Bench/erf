#include "ATMSIM_SBMSchema.H"
#include "ATMSIM_SBMPortableSignature.H"
#include "ATMSIM_SBMRepresentation.H"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace atmsim_sbm {

SchemaCheckResult SBMSchema::validate (const SBMSchemaSpec& spec)
{
    if (spec.pop_list.empty()) return {false, "at least one SBM spectral_group is required"};
    std::vector<int> ids;
    for (std::size_t i = 0; i < spec.pop_list.size(); ++i) {
        const auto& spectral_group = spec.pop_list[i];
        const auto grid_check = SizeBinGrid::validate(spectral_group.grid);
        if (!grid_check.valid) return {false, grid_check.message};
        if (spectral_group.grid.grid_coordinate != SpectrumAxisKind::Mass) {
            return {false, "reference SBM representations require individual-particle-mass coordinates"};
        }
        if (spectral_group.moment_scheme != MomentDegree::SingleMoment &&
            spectral_group.moment_scheme != MomentDegree::DoubleMoment) {
            return {false, "spectral_group moment mode is unsupported"};
        }
        if (spectral_group.distribution_id < 0 || spectral_group.meaning_key.empty() ||
            spectral_group.mass_unit_label.empty() || spectral_group.number_unit_label.empty()) {
            return {false, "spectral_group id, semantic id, and state units are required"};
        }
        if (spectral_group.moment_scheme == MomentDegree::SingleMoment) {
            for (std::size_t bin = 1; bin < spectral_group.grid.bin_anchors.size(); ++bin) {
                if (!(spectral_group.grid.bin_anchors[bin - 1] < spectral_group.grid.bin_anchors[bin])) {
                    return {false, "one-moment fixed bin_anchors must increase strictly across adjacent bins"};
                }
            }
        }
        if (std::find(ids.begin(), ids.end(), spectral_group.distribution_id) != ids.end()) {
            return {false, "spectral_group ids must be unique"};
        }
        ids.push_back(spectral_group.distribution_id);
    }
    const auto liquid_distribution = std::find_if(spec.pop_list.begin(), spec.pop_list.end(),
        [&](const SpectralDistributionSpec& spectral_group) {
            return spectral_group.distribution_id == spec.liquid_split.distribution_id;
        });
    if (liquid_distribution == spec.pop_list.end()) return {false, "liquid_distribution projection refers to an unknown spectral_group"};
    if (liquid_distribution->phase != DistributionForm::Aqueous) {
        return {false, "bulk condensevapor/rainfall_src projection must refer to a liquid_distribution spectral_group"};
    }
    if (spec.liquid_split.cloud_rain_boundary <= 0 ||
        spec.liquid_split.cloud_rain_boundary >= static_cast<int>(liquid_distribution->grid.edges.size()) - 1) {
        return {false, "condensevapor/rainfall_src split must be an interior liquid_distribution-spectral_group bin index"};
    }
    for (const auto& property : spec.companion_properties) {
        if (property.name.empty() || property.meaning_key.empty() || property.units.empty()) {
            return {false, "attached properties need name, semantic id, and units"};
        }
        if (std::find(ids.begin(), ids.end(), property.carrier_distribution) == ids.end()) {
            return {false, "attached property refers to an unknown spectral_group"};
        }
        if (property.may_share_mass && property.kind == PropertyCategory::MassCappedSubset) {
            return {false, "mass-bounded subset cannot overlap liquid_distribution mass"};
        }
        if (property.remap_rule != PropertyRemapRule::TotalsPreserving) {
            return {false, "P1 attached properties require carrier_fields-bin conservative remapping"};
        }
        if (!property.carried_flag) {
            return {false, "P1 attached properties must be carried_flag when registered"};
        }
        if (!std::isfinite(property.supp_lo_val) || property.supp_lo_val < amrex::Real(0.0)) {
            return {false, "attached-property supp_lo_val must be finite and nonnegative"};
        }
        if (!std::isnan(property.supp_hi_val) &&
            (!std::isfinite(property.supp_hi_val) || property.supp_hi_val < property.supp_lo_val)) {
            return {false, "attached-property supp_hi_val must be NaN or finite and >= supp_lo_val"};
        }
    }
    return {true, {}};
}

SBMSchema::SBMSchema (SBMSchemaSpec spec)
{
    const auto result = validate(spec);
    if (!result.valid) throw std::invalid_argument("invalid SBM layout: " + result.message);

    int offset = 0;
    for (std::size_t i = 0; i < spec.pop_list.size(); ++i) {
        const auto& input = spec.pop_list[i];
        DistributionSchema spectral_group{input.distribution_id, input.meaning_key, input.phase,
                                    SizeBinGrid(input.grid), input.moment_scheme,
                                    input.mass_unit_label, input.number_unit_label,
                                    offset, -1, 0, {}};
        spectral_group.component_total = spectral_group.grid.nbins();
        offset += spectral_group.component_total;
        if (spectral_group.moment_scheme == MomentDegree::DoubleMoment) {
            spectral_group.number_start = offset;
            spectral_group.component_total += spectral_group.grid.nbins();
            offset += spectral_group.grid.nbins();
        }
        m_distributions.push_back(std::move(spectral_group));
    }
    for (const auto& property : spec.companion_properties) {
        m_companions.push_back(property);
        auto carrier_fields = std::find_if(m_distributions.begin(), m_distributions.end(),
            [&](const DistributionSchema& candidate) {
                return candidate.distribution_id == m_companions.back().carrier_distribution;
            });
        if (carrier_fields == m_distributions.end()) {
            throw std::invalid_argument("attached property refers to an unknown spectral_group");
        }
        m_property_starts.push_back(offset);
        carrier_fields->property_state_starts.push_back(offset);
        offset += carrier_fields->grid.nbins();
    }
    m_ncomp = offset;

    std::vector<::atmsim_ancillary::CouplingRule> rules;
    m_liquid_split = spec.liquid_split;
    const auto liquid_distribution = std::find_if(m_distributions.begin(), m_distributions.end(),
        [&](const DistributionSchema& spectral_group) {
            return spectral_group.distribution_id == m_liquid_split.distribution_id;
        });
    const int split = m_liquid_split.cloud_rain_boundary;
    rules.push_back({"qc", liquid_distribution->mass_start, split});
    rules.push_back({"qr", liquid_distribution->mass_start + split, liquid_distribution->grid.nbins() - split});
    m_auxiliary_mapping = ::atmsim_ancillary::CouplingRuleSet(std::move(rules));
    if (!m_auxiliary_mapping.validate(m_ncomp).valid) {
        throw std::invalid_argument("SBM projection does not match layout");
    }

    std::ostringstream schema;
    schema << "sbm-layout-v1|ncomp=" << m_ncomp
           << "|constraint_policy=nonnegative-bin-mass-and-moments-v1"
           << "|projection=liquid_distribution-mass-sum-to-qc-qr-v1"
           << "|projection_population=" << m_liquid_split.distribution_id
           << "|projection_cloud_rain_split=" << m_liquid_split.cloud_rain_boundary << '|';
    for (const auto& p : m_distributions) {
        const auto identity = representation_signature(p.moment_scheme);
        schema << "spectral_group=" << p.distribution_id << ':' << p.meaning_key
               << ":phase=" << static_cast<int>(p.phase) << ':' << p.grid.identity()
               << ":moment=" << static_cast<int>(p.moment_scheme)
               << ":representation=" << identity.representation
               << ":reconstruction=" << identity.reconstruction
               << ":packet_transfer_tag=" << identity.packet_transfer_tag
               << ":mass_units=" << p.mass_unit_label
               << ":number_units=" << p.number_unit_label
               << ":mass=" << p.mass_start << ":number=" << p.number_start << '|';
    }
    for (std::size_t i = 0; i < m_companions.size(); ++i) {
        const auto& p = m_companions[i];
        schema << "property=" << p.name << ':' << p.meaning_key << ':' << p.units
               << ':' << p.carrier_distribution << ':' << static_cast<int>(p.kind)
               << ":remap=" << static_cast<int>(p.remap_rule)
               << ":support=" << static_cast<int>(p.support)
               << ":carried_flag=" << (p.carried_flag ? 1 : 0)
               << ":may_share_mass=" << (p.may_share_mass ? 1 : 0)
               << ":supp_lo_val=" << portable_real(p.supp_lo_val)
               << ":supp_hi_val=" << portable_real(p.supp_hi_val, true)
               << ":offset=" << m_property_starts[i] << '|';
    }
    m_schema_signature = schema.str();
}

int SBMSchema::property_start (const int property) const
{
    if (property < 0 || property >= static_cast<int>(m_property_starts.size())) {
        throw std::out_of_range("unknown SBM attached property");
    }
    return m_property_starts[static_cast<std::size_t>(property)];
}

int SBMSchema::mass_start (const int spectral_group) const
{
    for (const auto& p : m_distributions) if (p.distribution_id == spectral_group) return p.mass_start;
    throw std::out_of_range("unknown SBM spectral_group");
}

std::string SBMSchema::summary_text () const
{
    std::ostringstream out;
    out << "schema=" << m_schema_signature << "\ncomponents=" << m_ncomp << "\n";
    for (const auto& p : m_distributions) {
        const auto identity = representation_signature(p.moment_scheme);
        out << "spectral_group " << p.distribution_id << " bins=" << p.grid.nbins()
            << " meaning_key=" << p.meaning_key
            << " moment_scheme=" << static_cast<int>(p.moment_scheme)
            << " representation=" << identity.representation
            << " reconstruction=" << identity.reconstruction
            << " packet_transfer_tag=" << identity.packet_transfer_tag
            << " coord_unit_text=" << p.grid.coord_unit_text()
            << " mass_unit_label=" << p.mass_unit_label
            << " number_unit_label=" << p.number_unit_label
            << " mass_start=" << p.mass_start
            << " number_start=" << p.number_start << "\n";
    }
    const auto liquid_distribution = std::find_if(m_distributions.begin(), m_distributions.end(),
        [&](const DistributionSchema& spectral_group) {
            return spectral_group.distribution_id == m_liquid_split.distribution_id;
        });
    out << "projection qc=spectral_group" << liquid_distribution->distribution_id << "[0:" << m_liquid_split.cloud_rain_boundary
        << "] qr=spectral_group" << liquid_distribution->distribution_id << "[" << m_liquid_split.cloud_rain_boundary << ':'
        << liquid_distribution->grid.nbins() << "]\n";
    for (std::size_t i = 0; i < m_companions.size(); ++i) {
        out << "property " << m_companions[i].name
            << " kind=" << static_cast<int>(m_companions[i].kind)
            << " remap=" << static_cast<int>(m_companions[i].remap_rule)
            << " carrier_fields=" << m_companions[i].carrier_distribution
            << " offset=" << m_property_starts[i] << '\n';
    }
    return out.str();
}

::atmsim_ancillary::AncillaryStateLayout SBMSchema::auxiliary_schema () const
{
    std::vector<::atmsim_ancillary::ComponentSpec> components;
    components.reserve(static_cast<std::size_t>(m_ncomp));
    for (const auto& p : m_distributions) {
        for (int b = 0; b < p.grid.nbins(); ++b) {
            components.push_back({"spectral_group" + std::to_string(p.distribution_id) + ".mass." + std::to_string(b),
                                  p.meaning_key + ".mass", p.mass_unit_label});
        }
        if (p.number_start >= 0) {
            for (int b = 0; b < p.grid.nbins(); ++b) {
                components.push_back({"spectral_group" + std::to_string(p.distribution_id) + ".number." + std::to_string(b),
                                      p.meaning_key + ".number", p.number_unit_label});
            }
        }
    }
    for (std::size_t i = 0; i < m_companions.size(); ++i) {
        const auto& property = m_companions[i];
        const auto& carrier_fields = std::find_if(m_distributions.begin(), m_distributions.end(),
            [&](const DistributionSchema& candidate) {
                return candidate.distribution_id == property.carrier_distribution;
            });
        for (int b = 0; b < carrier_fields->grid.nbins(); ++b) {
            components.push_back({property.name + "." + std::to_string(b),
                                  property.meaning_key, property.units});
        }
    }
    return {m_schema_signature, std::move(components)};
}

}
