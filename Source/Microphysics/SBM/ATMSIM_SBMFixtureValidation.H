#ifndef ATMSIM_SBM_FIXTURE_VALIDATION_H_
#define ATMSIM_SBM_FIXTURE_VALIDATION_H_

#include "ATMSIM_SBMRebin.H"

#include <vector>

namespace atmsim_sbm {

struct FixtureInitialStateConformance {
    bool canonical{false};
    int distribution_id{-1};
    int bin{-1};
    MomentDegree moment_scheme{MomentDegree::SingleMoment};
};

inline FixtureInitialStateConformance
check_state_conformance (
    const SBMSchema& layout, const std::vector<amrex::Real>& state) noexcept
{
    FixtureInitialStateConformance result;
    if (state.size() != static_cast<std::size_t>(layout.ncomp())) return result;

    result.canonical = true;
    const int state_size = static_cast<int>(state.size());
    for (const auto& spectral_group : layout.pop_list()) {
        const auto view = select_population_view(layout, spectral_group.distribution_id);
        for (int bin = 0; bin < spectral_group.grid.nbins(); ++bin) {
            if (!rebin_detail::well_formed_persisted_bin_state(
                    view, bin, state.data(), state_size)) {
                result.canonical = false;
                result.distribution_id = spectral_group.distribution_id;
                result.bin = bin;
                result.moment_scheme = spectral_group.moment_scheme;
                return result;
            }
        }
    }
    return result;
}

}

#endif
