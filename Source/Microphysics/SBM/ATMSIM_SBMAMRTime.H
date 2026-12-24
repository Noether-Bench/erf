#ifndef ATMSIM_SBM_AMR_TIME_H_
#define ATMSIM_SBM_AMR_TIME_H_

#include <algorithm>
#include <cmath>
#include <limits>

namespace atmsim_sbm {

[[nodiscard]] inline bool sem_time_match (const double lhs,
                                                  const double rhs,
                                                  const double dt_min) noexcept
{
    if (!std::isfinite(lhs) || !std::isfinite(rhs) ||
        !std::isfinite(dt_min) || !(dt_min > 0.0)) {
        return false;
    }
    const double scale = std::max({1.0, std::abs(lhs), std::abs(rhs)});
    const double roundoff =
        16.0 * std::numeric_limits<double>::epsilon() * scale;
    const double tolerance = std::min(roundoff, dt_min / 32.0);
    return std::abs(lhs - rhs) <= tolerance;
}

[[nodiscard]] inline bool clock_matches_exact (const double lhs,
                                                        const double rhs) noexcept
{
    return std::isfinite(lhs) && std::isfinite(rhs) && lhs == rhs;
}

[[nodiscard]] inline bool times_within_step (const double state_clock,
                                              const double level_clock,
                                              const double tier_timestep) noexcept
{
    return tier_timestep > 0.0
        ? sem_time_match(state_clock, level_clock, tier_timestep)
        : clock_matches_exact(state_clock, level_clock);
}

}

#endif
