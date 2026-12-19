#ifndef ATMSIM_SBM_SCHEMA_H_
#define ATMSIM_SBM_SCHEMA_H_

#include "ATMSIM_SizeBinGrid.H"
#include "AtmSim_AncillaryStateLayout.H"
#include "ATMSIM_AuxiliaryCoupling.H"

#include <string>
#include <limits>
#include <vector>

namespace atmsim_sbm {

enum class PropertyCategory { AdditiveMass, TallyCarried, MassCappedSubset };
enum class PropertyRemapRule { TotalsPreserving, Independent };
enum class SupportNeed { None, MassRequired, PositiveTally };
enum class DistributionForm { Aqueous, Ice, Suspended, Generic };

struct SpectralDistributionSpec {
    int distribution_id{0};
    std::string meaning_key{"liquid_mass"};
    DistributionForm phase{DistributionForm::Aqueous};
    SizeBinGridSpec grid;
    MomentDegree moment_scheme{MomentDegree::SingleMoment};
    std::string mass_unit_label{"kg m^-3"};
    std::string number_unit_label{"m^-3"};
};

struct LiquidSplitSpec {
    int distribution_id{0};
    int cloud_rain_boundary{-1};
};

struct CompanionPropertyDescriptor {
    std::string name;
    std::string meaning_key;
    std::string units;
    int carrier_distribution{0};
    PropertyCategory kind{PropertyCategory::TallyCarried};
    SupportNeed support{SupportNeed::None};
    PropertyRemapRule remap_rule{PropertyRemapRule::TotalsPreserving};
    bool carried_flag{true};
    bool may_share_mass{false};
    amrex::Real supp_lo_val{0.0};
    amrex::Real supp_hi_val{std::numeric_limits<amrex::Real>::quiet_NaN()};
};

struct DistributionSchema {
    int distribution_id{0};
    std::string meaning_key;
    DistributionForm phase{DistributionForm::Generic};
    SizeBinGrid grid;
    MomentDegree moment_scheme{MomentDegree::SingleMoment};
    std::string mass_unit_label;
    std::string number_unit_label;
    int mass_start{0};
    int number_start{-1};
    int component_total{0};
    std::vector<int> property_state_starts;
};

struct SBMSchemaSpec {
    std::vector<SpectralDistributionSpec> pop_list;
    LiquidSplitSpec liquid_split;
    std::vector<CompanionPropertyDescriptor> companion_properties;
};

struct SchemaCheckResult {
    bool valid{false};
    std::string message;
};

class SBMSchema {
public:
    static SchemaCheckResult validate (const SBMSchemaSpec& spec);
    explicit SBMSchema (SBMSchemaSpec spec);

    [[nodiscard]] const std::vector<DistributionSchema>& pop_list () const noexcept { return m_distributions; }
    [[nodiscard]] const std::vector<CompanionPropertyDescriptor>& companion_properties () const noexcept { return m_companions; }
    [[nodiscard]] const ::atmsim_ancillary::CouplingRuleSet& auxiliary_mapping () const noexcept { return m_auxiliary_mapping; }
    [[nodiscard]] const LiquidSplitSpec& liquid_split () const noexcept { return m_liquid_split; }
    [[nodiscard]] int ncomp () const noexcept { return m_ncomp; }
    [[nodiscard]] int mass_start (const int spectral_group) const;
    [[nodiscard]] int property_start (const int property) const;
    [[nodiscard]] std::string schema_signature () const noexcept { return m_schema_signature; }
    [[nodiscard]] std::string summary_text () const;
    [[nodiscard]] ::atmsim_ancillary::AncillaryStateLayout auxiliary_schema () const;

private:
    std::vector<DistributionSchema> m_distributions;
    std::vector<CompanionPropertyDescriptor> m_companions;
    std::vector<int> m_property_starts;
    LiquidSplitSpec m_liquid_split;
    ::atmsim_ancillary::CouplingRuleSet m_auxiliary_mapping;
    int m_ncomp{0};
    std::string m_schema_signature;
};

}

#endif
