#ifndef ATMSIM_SBM_CLOUD_RAIN_SPLIT_H_
#define ATMSIM_SBM_CLOUD_RAIN_SPLIT_H_

#include "ATMSIM_SBMSchema.H"

#include <AMReX_MultiFab.H>

#include <vector>

namespace atmsim_sbm {

struct CloudRainSplitAmounts {
    amrex::Real qc{0.0};
    amrex::Real qr{0.0};
};

class SBMCloudRainSplit {
public:
    explicit SBMCloudRainSplit (const SBMSchema& layout);

    [[nodiscard]] CloudRainSplitAmounts apply (const std::vector<amrex::Real>& auxiliary) const;
    void split_into_core (const amrex::Box& box,
                        const amrex::Array4<const amrex::Real>& auxiliary,
                        const amrex::Array4<amrex::Real>& core,
                        int cloud_state_index, int rain_state_index) const;

    [[nodiscard]] int cloud_start () const noexcept { return m_cloud_start; }
    [[nodiscard]] int cloud_bin_count () const noexcept { return m_cloud_bin_count; }
    [[nodiscard]] int rain_start () const noexcept { return m_rain_start; }
    [[nodiscard]] int rain_bin_count () const noexcept { return m_rain_bin_count; }

private:
    int m_cloud_start{0};
    int m_cloud_bin_count{0};
    int m_rain_start{0};
    int m_rain_bin_count{0};
};

}

#endif
