#include "ATMSIM_SBMCloudRainSplit.H"

#include "AtmSim_IndexMap.H"

#include <AMReX_MFParallelFor.H>

#include <algorithm>
#include <stdexcept>

namespace atmsim_sbm {

SBMCloudRainSplit::SBMCloudRainSplit (const SBMSchema& layout)
{
    const auto& projection = layout.liquid_split();
    const auto p = std::find_if(layout.pop_list().begin(), layout.pop_list().end(),
        [&](const DistributionSchema& candidate) {
            return candidate.distribution_id == projection.distribution_id;
        });
    if (p == layout.pop_list().end()) {
        throw std::invalid_argument("SBM liquid_distribution projection references an unknown spectral_group");
    }
    m_cloud_start = p->mass_start;
    m_cloud_bin_count = projection.cloud_rain_boundary;
    m_rain_start = m_cloud_start + m_cloud_bin_count;
    m_rain_bin_count = p->grid.nbins() - m_cloud_bin_count;
}

CloudRainSplitAmounts SBMCloudRainSplit::apply (const std::vector<amrex::Real>& auxiliary) const
{
    if (m_rain_start + m_rain_bin_count > static_cast<int>(auxiliary.size())) {
        throw std::invalid_argument("auxiliary state is smaller than SBM projection");
    }
    CloudRainSplitAmounts result;
    for (int b = 0; b < m_cloud_bin_count; ++b) {
        result.qc += auxiliary[static_cast<std::size_t>(m_cloud_start + b)];
    }
    for (int b = 0; b < m_rain_bin_count; ++b) {
        result.qr += auxiliary[static_cast<std::size_t>(m_rain_start + b)];
    }
    return result;
}

void SBMCloudRainSplit::split_into_core (const amrex::Box& box,
                                       const amrex::Array4<const amrex::Real>& auxiliary,
                                       const amrex::Array4<amrex::Real>& core,
                                       const int cloud_state_index,
                                       const int rain_state_index) const
{
    const int cloud_start = m_cloud_start;
    const int cloud_bin_count = m_cloud_bin_count;
    const int rain_start = m_rain_start;
    const int rain_bin_count = m_rain_bin_count;
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
        amrex::Real qc = amrex::Real(0.0);
        amrex::Real qr = amrex::Real(0.0);
        for (int b = 0; b < cloud_bin_count; ++b) qc += auxiliary(i,j,k,cloud_start+b);
        for (int b = 0; b < rain_bin_count; ++b) qr += auxiliary(i,j,k,rain_start+b);
        core(i,j,k,cloud_state_index) = qc;
        core(i,j,k,rain_state_index) = qr;
    });
}

}
