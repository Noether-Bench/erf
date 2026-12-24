#ifndef ATMSIM_SBM_REPRESENTATION_H_
#define ATMSIM_SBM_REPRESENTATION_H_

#include "ATMSIM_SizeBinGrid.H"

namespace atmsim_sbm {

struct RepresentationTags {
    const char* representation;
    const char* reconstruction;
    const char* packet_transfer_tag;
};

[[nodiscard]] constexpr RepresentationTags
representation_signature (const MomentDegree mode) noexcept
{
    switch (mode) {
    case MomentDegree::SingleMoment:
        return {"fixed-pivot-1m-v1", "fixed-pivot-delta-v1", "fixed-pivot-two-center-v1"};
    case MomentDegree::DoubleMoment:
        return {"interval-2m-v1", "mean-delta-2m-v1", "actual-mass-interval-v1"};
    }
    return {"invalid-representation", "invalid-reconstruction", "invalid-packet-remap"};
}

}

#endif
