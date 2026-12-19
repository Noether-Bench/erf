#ifndef ATMSIM_ANCILLARY_STATE_LAYOUT_H_
#define ATMSIM_ANCILLARY_STATE_LAYOUT_H_

#include <string>
#include <utility>
#include <vector>

namespace atmsim_ancillary {

struct ComponentSpec {
    std::string name;
    std::string meaning_key;
    std::string units;
};

class AncillaryStateLayout {
public:
    AncillaryStateLayout () = default;
    AncillaryStateLayout (std::string layout_tag,
                          std::vector<ComponentSpec> components)
        : m_layout_tag(std::move(layout_tag)), m_component_specs(std::move(components)) {}

    [[nodiscard]] const std::string& layout_tag () const noexcept { return m_layout_tag; }
    [[nodiscard]] int ncomp () const noexcept { return static_cast<int>(m_component_specs.size()); }
    [[nodiscard]] const std::vector<ComponentSpec>& components () const noexcept {
        return m_component_specs;
    }

private:
    std::string m_layout_tag;
    std::vector<ComponentSpec> m_component_specs;
};

}

#endif
