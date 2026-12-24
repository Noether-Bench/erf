#include "ATMSIM_AuxiliaryCoupling.H"

#include <set>

namespace atmsim_ancillary {

CouplingValidation CouplingRuleSet::validate (const int source_comp_count) const
{
    if (source_comp_count < 0) return {false, "negative auxiliary component count"};
    std::set<std::string> targets;
    std::vector<int> seen(static_cast<std::size_t>(source_comp_count), 0);
    for (const auto& rule : m_couplings) {
        if (rule.target.empty()) return {false, "projection target is empty"};
        if (rule.target_class != CouplingTargetClass::BulkTarget) {
            return {false, "non-bulk target cannot be used by this coupling projection"};
        }
        if (rule.source_class != CouplingSourceClass::TracerMass) {
            return {false, "only auxiliary mass components may enter this coupling projection"};
        }
        if (!targets.insert(rule.target).second) return {false, "duplicate projection target"};
        if (rule.source_first < 0 || rule.source_span <= 0 ||
            rule.source_first > source_comp_count ||
            rule.source_span > source_comp_count - rule.source_first) {
            return {false, "projection source range is outside the auxiliary state"};
        }
        for (int c = rule.source_first; c < rule.source_first + rule.source_span; ++c) {
            if (seen[static_cast<std::size_t>(c)] != 0) return {false, "overlapping projection source ranges"};
            seen[static_cast<std::size_t>(c)] = 1;
        }
    }
    return {true, {}};
}

}
