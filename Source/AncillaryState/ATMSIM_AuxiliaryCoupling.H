#ifndef ATMSIM_AUXILIARY_COUPLING_H_
#define ATMSIM_AUXILIARY_COUPLING_H_

#include <string>
#include <utility>
#include <vector>

namespace atmsim_ancillary {

enum class CouplingTargetClass { BulkTarget, WaterVapor, Number, BoundMaterial };
enum class CouplingSourceClass { TracerMass, TracerNumber, BoundMaterial };

struct CouplingRule {
    std::string target;
    int source_first{0};
    int source_span{0};
    CouplingTargetClass target_class{CouplingTargetClass::BulkTarget};
    CouplingSourceClass source_class{CouplingSourceClass::TracerMass};
};

struct CouplingValidation {
    bool valid{false};
    std::string message;
};

class CouplingRuleSet {
public:
    CouplingRuleSet () = default;
    explicit CouplingRuleSet (std::vector<CouplingRule> rules)
        : m_couplings(std::move(rules)) {}

    [[nodiscard]] const std::vector<CouplingRule>& rules () const noexcept { return m_couplings; }
    [[nodiscard]] CouplingValidation validate (const int source_comp_count) const;

private:
    std::vector<CouplingRule> m_couplings;
};

}

#endif
