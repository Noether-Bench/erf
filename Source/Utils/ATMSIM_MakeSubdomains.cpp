#include "ATMSIM.H"

using namespace amrex;

void
ATMSIM::partition_boxes_into_bins (const BoxList& bl, Vector<BoxArray>& bins)
{
    Vector<BoxList> bin_box_lists;

    bins.clear();

    for (auto bx : bl)
    {
        Box gbx(bx); gbx.grow(1);

        Vector<int> touched;
        for (int j = 0; j < bin_box_lists.size(); ++j) {
            for (auto const& b : bin_box_lists[j])
            {
                if (gbx.intersects(b)) {
                    touched.push_back(j);
                    break;
                }
            }
        }

        if (!(touched.empty())) {
            BoxList& keep = bin_box_lists[touched[0]];
            keep.push_back(bx);
            for (int n = int(touched.size())-1; n >= 1; --n) {
                keep.join(bin_box_lists[touched[n]]);
                bin_box_lists.erase(bin_box_lists.begin() + touched[n]);
            }
        } else {
            BoxList seed_bin;
            seed_bin.push_back(bx);
            bin_box_lists.push_back(seed_bin);
        }
    }

#ifdef AMREX_DEBUG
    for (int i = 0; i < bin_box_lists.size(); ++i) {
        for (int j = i+1; j < bin_box_lists.size(); ++j) {
            for (auto const& bi : bin_box_lists[i]) {
                Box gbi(bi); gbi.grow(1);
                for (auto const& bj : bin_box_lists[j]) {
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!gbi.intersects(bj),
                        "partition_boxes_into_bins: boxes in different subdomains are adjacent");
                }
            }
        }
    }
#endif

    for (int i = 0; i < bin_box_lists.size(); ++i) {
        bins.push_back(BoxArray(bin_box_lists[i]));
    }
}
