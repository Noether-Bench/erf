#include <ATMSIM.H>
#include "AtmSim_Constants.H"
#include <AtmSim_DeriveFields.H>

using namespace amrex;

void
tag_within_radius (const Geometry& cgeom, TagBoxArray* tags,
                          const Real vortex_center_x, const Real vortex_center_y, const Real tag_radius);

bool
ATMSIM::LocateInitialCycloneCenter (int levc,
                     const MultiFab& mf_cc_velocity,
                     const Real wind_mag_thresh,
                     Real& vortex_center_x, Real& vortex_center_y)
{
    const auto dx = geom[levc].CellSizeArray();
    const auto prob_lo = geom[levc].ProbLoArray();

    Gpu::DeviceVector<Real> device_xy_sum(2, zero);
    Gpu::DeviceVector<int>  d_hit_flag(1,0);

    Real* device_xy_sum_ptr = device_xy_sum.data();
    int*   device_count_ptr = d_hit_flag.data();

    for (MFIter mfi(mf_cc_velocity); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.validbox();
        const Array4<const Real>& cc_vel_view = mf_cc_velocity.const_array(mfi);

        ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k)
        {
            Real magnitude = std::sqrt(cc_vel_view(i,j,k,0) * cc_vel_view(i,j,k,0) +
                                       cc_vel_view(i,j,k,1) * cc_vel_view(i,j,k,1) +
                                       cc_vel_view(i,j,k,2) * cc_vel_view(i,j,k,2));

            magnitude *= Real(3.6);

            Real z = prob_lo[2] + (k + half_value) * dx[2];

            if (z < Real(2000.) && magnitude > wind_mag_thresh) {
                Gpu::Atomic::Add(&device_count_ptr[0], 1);

                Real x = prob_lo[0] + (i + half_value) * dx[0];
                Real y = prob_lo[1] + (j + half_value) * dx[1];

                Gpu::Atomic::Add(&device_xy_sum_ptr[0],x);
                Gpu::Atomic::Add(&device_xy_sum_ptr[1],y);
            }
        });
    }

    amrex::Gpu::streamSynchronize();

    Vector<int> host_hit_count(1,0);
    Gpu::copy(Gpu::deviceToHost, d_hit_flag.begin(), d_hit_flag.end(), host_hit_count.begin());
    ParallelAllReduce::Sum(host_hit_count.data(), host_hit_count.size(), ParallelContext::CommunicatorAll());

    if (host_hit_count[0] > 0) {
        Vector<Real> host_xy_sum(2,-sentinel_large_value);
        Gpu::copy(Gpu::deviceToHost, device_xy_sum.begin(), device_xy_sum.end(), host_xy_sum.begin());

        ParallelAllReduce::Sum(host_xy_sum.data(), host_xy_sum.size(), ParallelContext::CommunicatorAll());

        vortex_center_x = host_xy_sum[0]/host_hit_count[0];
        vortex_center_y = host_xy_sum[1]/host_hit_count[0];

    } else {
        vortex_center_x = -sentinel_large_value;
        vortex_center_y = -sentinel_large_value;
    }

    return (host_hit_count[0] > 0);
}

void
tag_within_radius (const Geometry& cgeom, TagBoxArray* tags,
                          const Real vortex_center_x, const Real vortex_center_y, const Real tag_radius)
{
    const auto dx      = cgeom.CellSizeArray();
    const auto prob_lo = cgeom.ProbLoArray();

    for (MFIter mfi(*tags); mfi.isValid(); ++mfi) {
        TagBox& tag = (*tags)[mfi];
        auto tag_view = tag.array();

        const Box& tile_box = mfi.tilebox();

        ParallelFor(tile_box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            Real x = prob_lo[0] + (i + half_value) * dx[0];
            Real y = prob_lo[1] + (j + half_value) * dx[1];

            Real dist = std::sqrt((x - vortex_center_x)*(x - vortex_center_x) + (y - vortex_center_y)*(y - vortex_center_y));

            if (dist < tag_radius) {
                tag_view(i,j,k) = TagBox::SET;
            }
        });
    }
}

void
ATMSIM::CycloneTracker (int levc,
                       double time,
                       const MultiFab& mf_cc_velocity,
                       const Real wind_mag_thresh,
                       TagBoxArray* tags)
{
    bool eye_located;

    Real vortex_center_x, vortex_center_y;

    if (time==zero || cyclone_eye_track_xy.empty()) {
        eye_located = LocateInitialCycloneCenter(levc, mf_cc_velocity, wind_mag_thresh, vortex_center_x, vortex_center_y);
    } else {
        eye_located = true;
        const auto& last = cyclone_eye_track_xy.back();
        vortex_center_x = last[0];
        vortex_center_y = last[1];
    }

    if (eye_located) {
        const int exponent = max_level-1-levc;
        Real tag_radius = std::ldexp(Real(4.e5), exponent);
        tag_within_radius(geom[levc], tags, vortex_center_x, vortex_center_y, tag_radius);
    }
}
