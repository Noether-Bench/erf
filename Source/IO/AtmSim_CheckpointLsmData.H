#ifndef ATMSIM_CHECKPOINT_LSM_DATA_H_
#define ATMSIM_CHECKPOINT_LSM_DATA_H_

#include <cstddef>
#include <string>
#include <vector>

namespace atmsim_checkpoint_lsm_data {

inline bool
is_stored_alone (const std::vector<std::string>& names, const std::size_t ivar)
{
    return ivar < names.size() && (names[ivar] == "snowfall_src" || names[ivar] == "snow_height");
}

inline std::string
lsm_entry_stem (const std::vector<std::string>& names, const std::size_t ivar)
{
    if (is_stored_alone(names, ivar)) {
        return "LsmData_" + names[ivar];
    }
    std::size_t index = ivar;
    for (std::size_t k = 0; k < ivar; ++k) {
        if (is_stored_alone(names, k)) { --index; }
    }
    return "LsmData" + std::to_string(index);
}

inline bool
is_optional_field (const std::vector<std::string>& names, const std::size_t ivar)
{
    return is_stored_alone(names, ivar);
}

}

#endif
