#include <AMReX.H>
#include <AMReX_MultiFab.H>

using namespace amrex;

void
thin_sheet_wall_dist (std::unique_ptr<MultiFab>& wall_dist,
                    Vector<IntVect>& xfaces,
                    Vector<IntVect>& yfaces,
                    Vector<IntVect>& z_face_list,
                    const Geometry& geomdata,
                    std::unique_ptr<MultiFab>& z_phys_center)
{
    BL_PROFILE("thin_sheet_wall_dist()");

    const auto prob_lo = geomdata.ProbLoArray();
    const auto dx      = geomdata.CellSizeArray();

    const bool terrain_enabled = (z_phys_center != nullptr);
    if (terrain_enabled) {
        Error("Thinbody wall dist calc not implemented for terrain yet");
    }

    Gpu::DeviceVector<IntVect> x_faces_dev(xfaces.size());
    Gpu::DeviceVector<IntVect> y_faces_dev(yfaces.size());
    Gpu::DeviceVector<IntVect> z_faces_dev(z_face_list.size());
    Gpu::copyAsync(Gpu::hostToDevice, xfaces.begin(), xfaces.end(), x_faces_dev.begin());
    Gpu::copyAsync(Gpu::hostToDevice, yfaces.begin(), yfaces.end(), y_faces_dev.begin());
    Gpu::copyAsync(Gpu::hostToDevice, z_face_list.begin(), z_face_list.end(), z_faces_dev.begin());
    auto const* x_faces_dev_ptr = x_faces_dev.data();
    auto const* y_faces_dev_ptr = y_faces_dev.data();
    auto const* z_faces_dev_ptr = z_faces_dev.data();
    const auto x_face_count = x_faces_dev.size();
    const auto y_face_count = y_faces_dev.size();
    const auto z_face_count = z_faces_dev.size();

    for (MFIter mfi(*wall_dist); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();

        auto wall_dist_view      = wall_dist->array(mfi);

        if (!terrain_enabled) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                Real xr = prob_lo[0] + (i + Real(0.5)) * dx[0];
                Real yr = prob_lo[1] + (j + Real(0.5)) * dx[1];
                Real zr = prob_lo[2] + (k + Real(0.5)) * dx[2];

                for (std::size_t iface=0; iface < x_face_count; ++iface) {
                    int ii = x_faces_dev_ptr[iface][0];
                    int jj = x_faces_dev_ptr[iface][1];
                    int kk = x_faces_dev_ptr[iface][2];
                    Real xfc = prob_lo[0] +  ii            * dx[0];
                    Real y0  = prob_lo[1] +  jj            * dx[1];
                    Real y1  = prob_lo[1] + (jj+1)         * dx[1];
                    Real z0  = prob_lo[2] +  kk            * dx[2];
                    Real z1  = prob_lo[2] + (kk+1)         * dx[2];
                    Real yn  = amrex::min(amrex::max(yr, y0), y1);
                    Real zn  = amrex::min(amrex::max(zr, z0), z1);
                    Real wd2 = wall_dist_view(i, j, k) * wall_dist_view(i, j, k);
                    wd2 = min(wd2, (xfc-xr)*(xfc-xr) + (yn-yr)*(yn-yr) + (zn-zr)*(zn-zr));
                    wall_dist_view(i, j, k) = std::sqrt(wd2);
                }

                for (std::size_t iface=0; iface < y_face_count; ++iface) {
                    int ii = y_faces_dev_ptr[iface][0];
                    int jj = y_faces_dev_ptr[iface][1];
                    int kk = y_faces_dev_ptr[iface][2];
                    Real yfc = prob_lo[1] +  jj            * dx[1];
                    Real x0  = prob_lo[0] +  ii            * dx[0];
                    Real x1  = prob_lo[0] + (ii+1)         * dx[0];
                    Real z0  = prob_lo[2] +  kk            * dx[2];
                    Real z1  = prob_lo[2] + (kk+1)         * dx[2];
                    Real xn  = amrex::min(amrex::max(xr, x0), x1);
                    Real zn  = amrex::min(amrex::max(zr, z0), z1);
                    Real wd2 = wall_dist_view(i, j, k) * wall_dist_view(i, j, k);
                    wd2 = min(wd2, (xn-xr)*(xn-xr) + (yfc-yr)*(yfc-yr) + (zn-zr)*(zn-zr));
                    wall_dist_view(i, j, k) = std::sqrt(wd2);
                }

                for (std::size_t iface=0; iface < z_face_count; ++iface) {
                    int ii = z_faces_dev_ptr[iface][0];
                    int jj = z_faces_dev_ptr[iface][1];
                    int kk = z_faces_dev_ptr[iface][2];
                    Real zfc = prob_lo[2] +  kk            * dx[2];
                    Real x0  = prob_lo[0] +  ii            * dx[0];
                    Real x1  = prob_lo[0] + (ii+1)         * dx[0];
                    Real y0  = prob_lo[1] +  jj            * dx[1];
                    Real y1  = prob_lo[1] + (jj+1)         * dx[1];
                    Real xn  = amrex::min(amrex::max(xr, x0), x1);
                    Real yn  = amrex::min(amrex::max(yr, y0), y1);
                    Real wd2 = wall_dist_view(i, j, k) * wall_dist_view(i, j, k);
                    wd2 = min(wd2, (xn-xr)*(xn-xr) + (yn-yr)*(yn-yr) + (zfc-zr)*(zfc-zr));
                    wall_dist_view(i, j, k) = std::sqrt(wd2);
                }
            });
        }
    }
}
