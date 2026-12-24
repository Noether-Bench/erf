
#include <ATMSIM.H>
#include <ATMSIM_HorizontalTiles.H>
#include <AMReX_PlotFileUtil.H>
#include <filesystem>
#include <numeric>
#include <algorithm>

using namespace amrex;
namespace fs = std::filesystem;

void ApplyZeroGradientBCs (const Geometry& geom, MultiFab& mf_cell_data);

Vector<Real>
default_comp_amplitudes =
{
    0.01,
    1.0,
    1.0,
    1.0,
    0.5,
    1.0e-6,
    1.0e-6,
    1.0e-6
};

void
ATMSIM::sample_noise_perturbations (const int lev,
                                  MultiFab& mf_cc_perturbation)
{
    const MultiFab& src = vars_next[lev][Vars::cons];

    int ncomp = 8;
    mf_cc_perturbation.define(src.boxArray(), src.DistributionMap(),
                      ncomp, src.nGrow());

    for (MFIter mfi(mf_cc_perturbation, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();

        auto const& deviation_arr = mf_cc_perturbation.array(mfi);

        amrex::ParallelForRNG(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n,
                             const amrex::RandomEngine& engine) noexcept
        {
            deviation_arr(i,j,k,n) = amrex::Real(2.0) * amrex::Random(engine) - amrex::Real(1.0);
        });
    }
}

void ScaleEachComponentToUnitRms (MultiFab& mf_cc_perturbation)
{
    const int ncomp = mf_cc_perturbation.nComp();

    for (int n = 0; n < ncomp; ++n)
    {
        ReduceOps<ReduceOpSum, ReduceOpSum> reduce_op;
        ReduceData<Real, Long> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;

        for (MFIter mfi(mf_cc_perturbation, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto const& arr = mf_cc_perturbation.const_array(mfi);

            reduce_op.eval(bx, reduce_data,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> ReduceTuple
                {
                    Real v = arr(i, j, k, n);
                    return { v * v, 1L };
                });
        }

        auto rv      = reduce_data.value(reduce_op);
        Real host_sum_squares = amrex::get<0>(rv);
        Long host_count = amrex::get<1>(rv);

        ParallelDescriptor::ReduceRealSum(host_sum_squares);
        ParallelDescriptor::ReduceLongSum(host_count);

        if (host_count > 0)
        {
            Real rms = std::sqrt(host_sum_squares / static_cast<Real>(host_count));
            if (rms > zero) {
                mf_cc_perturbation.mult(one / rms, n, 1);
            }
        }
    }
}


void
ATMSIM::smooth_perturbation_field (const int lev, MultiFab& mf_cc_perturbation)
{
    const Geometry& gm = geom[lev];
    const Real dx = gm.CellSize(0);
    const Real dy = gm.CellSize(1);
    const Real dz = gm.CellSize(2);

    const Real sigma = solveConfig.ensemble_correlation_radius;

    const int rx = static_cast<int>(std::ceil(3.0 * sigma / dx));
    const int ry = static_cast<int>(std::ceil(3.0 * sigma / dy));
    const int rz = static_cast<int>(std::ceil(3.0 * sigma / dz));

    const int ncomp = mf_cc_perturbation.nComp();

    auto build_gaussian_kernel_1d = [](int r, Real d, Real sig) {
        Vector<Real> w(2*r + 1);
        for (int m = -r; m <= r; ++m) {
            w[m + r] = std::exp(-(m * m * d * d) / (2.0 * sig * sig));
        }
        const Real sum = std::accumulate(w.begin(), w.end(), Real(0.0));
        std::transform(w.begin(), w.end(), w.begin(), [sum](Real v) { return v / sum; });
        return w;
    };

    Vector<Real> kernel_x_host = build_gaussian_kernel_1d(rx, dx, sigma);
    Vector<Real> kernel_y_host = build_gaussian_kernel_1d(ry, dy, sigma);
    Vector<Real> kernel_z_host = build_gaussian_kernel_1d(rz, dz, sigma);

    Gpu::DeviceVector<Real> kernel_x_dev(kernel_x_host.size()), kernel_y_dev(kernel_y_host.size()), kernel_z_dev(kernel_z_host.size());
    Gpu::copy(Gpu::hostToDevice, kernel_x_host.begin(), kernel_x_host.end(), kernel_x_dev.begin());
    Gpu::copy(Gpu::hostToDevice, kernel_y_host.begin(), kernel_y_host.end(), kernel_y_dev.begin());
    Gpu::copy(Gpu::hostToDevice, kernel_z_host.begin(), kernel_z_host.end(), kernel_z_dev.begin());

    Real const* wx = kernel_x_dev.data();
    Real const* wy = kernel_y_dev.data();
    Real const* wz = kernel_z_dev.data();

    IntVect ngrow(AMREX_D_DECL(rx, ry, rz));
    MultiFab mf_tmp(mf_cc_perturbation.boxArray(), mf_cc_perturbation.DistributionMap(), ncomp, ngrow);
    auto refresh_padded = [&] () {
        MultiFab::Copy(mf_tmp, mf_cc_perturbation, 0, 0, ncomp, 0);
        ApplyZeroGradientBCs(gm, mf_tmp);
    };

    refresh_padded();
    for (MFIter mfi(mf_cc_perturbation, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        auto const& in  = mf_tmp.const_array(mfi);
        auto const& out = mf_cc_perturbation.array(mfi);
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
            Real sum = 0.0;
            for (int m = -rx; m <= rx; ++m) {
                sum += wx[m + rx] * in(i + m, j, k, n);
            }
            out(i, j, k, n) = sum;
        });
    }

    refresh_padded();
    for (MFIter mfi(mf_cc_perturbation, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        auto const& in  = mf_tmp.const_array(mfi);
        auto const& out = mf_cc_perturbation.array(mfi);
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
            Real sum = 0.0;
            for (int nn = -ry; nn <= ry; ++nn) {
                sum += wy[nn + ry] * in(i, j + nn, k, n);
            }
            out(i, j, k, n) = sum;
        });
    }

    refresh_padded();
    for (MFIter mfi(mf_cc_perturbation, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        auto const& in  = mf_tmp.const_array(mfi);
        auto const& out = mf_cc_perturbation.array(mfi);
        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept {
            Real sum = 0.0;
            for (int p = -rz; p <= rz; ++p) {
                sum += wz[p + rz] * in(i, j, k + p, n);
            }
            out(i, j, k, n) = sum;
        });
    }

    ScaleEachComponentToUnitRms(mf_cc_perturbation);
}

void ApplyZeroGradientBCs (const Geometry& geom,
                      MultiFab& mf_cell_data)
{

    mf_cell_data.FillBoundary(geom.periodicity());
    const Box& domain = geom.Domain();

    const bool periodic_x = geom.isPeriodic(0);
    const bool cyclic_y = geom.isPeriodic(1);
    const bool wraps_z = geom.isPeriodic(2);

    for (MFIter mfi(mf_cell_data, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& gbx = mfi.growntilebox();
        const Box& vbx = mfi.validbox();

        auto const& arr = mf_cell_data.array(mfi);
        int ncomp = mf_cell_data.nComp();

        ParallelFor(gbx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
        {
            if (vbx.contains(i,j,k)) return;

            int ii = i;
            int jj = j;
            int kk = k;

             if (!periodic_x) {
                ii = amrex::max(domain.smallEnd(0),
                                amrex::min(i, domain.bigEnd(0)));
            }

            if (!cyclic_y) {
                jj = amrex::max(domain.smallEnd(1),
                                amrex::min(j, domain.bigEnd(1)));
            }

            if (!wraps_z) {
                kk = amrex::max(domain.smallEnd(2),
                                amrex::min(k, domain.bigEnd(2)));
            }

            arr(i,j,k,n) = arr(ii,jj,kk,n);
        });
    }
}


void
LoadBinaryBackgroundFile (const std::string& custom_file_path,
                        int& nx, int& ny, int& nz,
                        int& ng, int& ncomp,
                        std::array<Real,3>& ext_domain_lo,
                        std::array<Real,3>& ext_domain_hi,
                        Vector<Real>& data_air_density,
                        Vector<Real>& data_potential_temp,
                        Vector<Real>& data_vel_x,
                        Vector<Real>& data_vel_y,
                        Vector<Real>& data_vel_z,
                        Vector<Real>& data_vapor_mix,
                        Vector<Real>& data_cloud_mix,
                        Vector<Real>& data_rain_mix)
{
    std::ifstream ifs(custom_file_path, std::ios::binary);
    if (!ifs.is_open()) {
        Abort("Failed to open file " + custom_file_path + " for reading");
    }

    ifs.read(reinterpret_cast<char*>(&nx), sizeof(int));
    ifs.read(reinterpret_cast<char*>(&ny), sizeof(int));
    ifs.read(reinterpret_cast<char*>(&nz), sizeof(int));

    ifs.read(reinterpret_cast<char*>(&ng), sizeof(int));
    ifs.read(reinterpret_cast<char*>(&ncomp), sizeof(int));

    ifs.read(reinterpret_cast<char*>(&ext_domain_lo[0]), sizeof(Real));
    ifs.read(reinterpret_cast<char*>(&ext_domain_lo[1]), sizeof(Real));
    ifs.read(reinterpret_cast<char*>(&ext_domain_lo[2]), sizeof(Real));

    ifs.read(reinterpret_cast<char*>(&ext_domain_hi[0]), sizeof(Real));
    ifs.read(reinterpret_cast<char*>(&ext_domain_hi[1]), sizeof(Real));
    ifs.read(reinterpret_cast<char*>(&ext_domain_hi[2]), sizeof(Real));
    if (!ifs) {
        Abort("Truncated header in " + custom_file_path);
    }

    const std::size_t ncell = static_cast<std::size_t>(nx) * ny * nz;

    data_air_density.resize(ncell);
    data_potential_temp.resize(ncell);
    data_vel_x.resize(ncell);
    data_vel_y.resize(ncell);
    data_vel_z.resize(ncell);
    data_vapor_mix.resize(ncell);
    data_cloud_mix.resize(ncell);
    data_rain_mix.resize(ncell);

    std::size_t idx = 0;

    for (int k = 0; k < nz; ++k)
    {
        for (int j = 0; j < ny; ++j)
        {
            for (int i = 0; i < nx; ++i)
            {
                Real x, y, z;
                ifs.read(reinterpret_cast<char*>(&x), sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&y), sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&z), sizeof(Real));

                ifs.read(reinterpret_cast<char*>(&data_air_density[idx]),   sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&data_potential_temp[idx]), sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&data_vel_x[idx]),  sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&data_vel_y[idx]),  sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&data_vel_z[idx]),  sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&data_vapor_mix[idx]),  sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&data_cloud_mix[idx]),  sizeof(Real));
                ifs.read(reinterpret_cast<char*>(&data_rain_mix[idx]),  sizeof(Real));

                ++idx;
            }
        }
    }
    if (!ifs) {
        Abort("Unexpected end of data in " + custom_file_path);
    }

    ifs.close();
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
int idx (int i, int j, int k, int nx, int ny)
{
    return i + nx * (j + ny * k);
}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
Real blend_eight_corners (
    const Real* f,
    int i, int j, int k,
    Real tx, Real ty, Real tz,
    int nx, int ny, int nz)
{
    int i1 = amrex::min(i+1, nx-1);
    int j1 = amrex::min(j+1, ny-1);
    int k1 = amrex::min(k+1, nz-1);

    Real corner_000 = f[idx(i ,j ,k ,nx,ny)];
    Real corner_100 = f[idx(i1,j ,k ,nx,ny)];
    Real corner_010 = f[idx(i ,j1,k ,nx,ny)];
    Real corner_110 = f[idx(i1,j1,k ,nx,ny)];
    Real corner_001 = f[idx(i ,j ,k1,nx,ny)];
    Real corner_101 = f[idx(i1,j ,k1,nx,ny)];
    Real corner_011 = f[idx(i ,j1,k1,nx,ny)];
    Real corner_111 = f[idx(i1,j1,k1,nx,ny)];

    Real c00 = corner_000*(1-tx) + corner_100*tx;
    Real c10 = corner_010*(1-tx) + corner_110*tx;
    Real c01 = corner_001*(1-tx) + corner_101*tx;
    Real c11 = corner_011*(1-tx) + corner_111*tx;

    Real c0 = c00*(1-ty) + c10*ty;
    Real c1 = c01*(1-ty) + c11*ty;

    return c0*(1-tz) + c1*tz;
}

void
ResampleCoarseOntoFineGrid (
    const Vector<Real>& data_air_density,
    const Vector<Real>& data_potential_temp,
    const Vector<Real>& data_vel_x,
    const Vector<Real>& data_vel_y,
    const Vector<Real>& data_vel_z,
    const Vector<Real>& data_vapor_mix,
    const Vector<Real>& data_cloud_mix,
    const Vector<Real>& data_rain_mix,
    int nx, int ny, int nz,
    const std::array<Real,3>& problo,
    const std::array<Real,3>& probhi,
    MultiFab& mf_fine_target,
    const Geometry& geom_fine)
{
    Real coarse_dx[3];
    coarse_dx[0] = (probhi[0] - problo[0]) / nx;
    coarse_dx[1] = (probhi[1] - problo[1]) / ny;
    coarse_dx[2] = (probhi[2] - problo[2]) / nz;

    const auto fine_domain_lo = geom_fine.ProbLoArray();
    const auto fine_spacing     = geom_fine.CellSizeArray();

    amrex::Gpu::DeviceVector<Real> d_air_density(data_air_density.size());
    amrex::Gpu::DeviceVector<Real> dev_potential_temp(data_potential_temp.size());
    amrex::Gpu::DeviceVector<Real> dev_vel_x(data_vel_x.size());
    amrex::Gpu::DeviceVector<Real> dev_vel_y(data_vel_y.size());
    amrex::Gpu::DeviceVector<Real> dev_vel_z(data_vel_z.size());
    amrex::Gpu::DeviceVector<Real> dev_vapor_mix(data_vapor_mix.size());
    amrex::Gpu::DeviceVector<Real> dev_cloud_mix(data_cloud_mix.size());
    amrex::Gpu::DeviceVector<Real> dev_rain_mix(data_rain_mix.size());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_air_density.begin(), data_air_density.end(),
                      d_air_density.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_potential_temp.begin(), data_potential_temp.end(),
                      dev_potential_temp.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_vel_x.begin(), data_vel_x.end(),
                      dev_vel_x.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_vel_y.begin(), data_vel_y.end(),
                      dev_vel_y.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_vel_z.begin(), data_vel_z.end(),
                      dev_vel_z.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_vapor_mix.begin(), data_vapor_mix.end(),
                      dev_vapor_mix.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_cloud_mix.begin(), data_cloud_mix.end(),
                      dev_cloud_mix.begin());

    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                      data_rain_mix.begin(), data_rain_mix.end(),
                      dev_rain_mix.begin());

    const Real* air_density_ptr   = d_air_density.data();
    const Real* potential_temp_ptr = dev_potential_temp.data();
    const Real* xvel_dev_ptr  = dev_vel_x.data();
    const Real* yvel_dev_ptr  = dev_vel_y.data();
    const Real* zvel_dev_ptr  = dev_vel_z.data();
    const Real* vapor_mix_ptr    = dev_vapor_mix.data();
    const Real* cloud_mix_ptr    = dev_cloud_mix.data();
    const Real* rain_mix_ptr = dev_rain_mix.data();

    for (MFIter mfi(mf_fine_target); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.validbox();
        auto arr = mf_fine_target.array(mfi);

        amrex::ParallelFor(bx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real x = fine_domain_lo[0] + (i + half_value) * fine_spacing[0];
            Real y = fine_domain_lo[1] + (j + half_value) * fine_spacing[1];
            Real z = fine_domain_lo[2] + (k + half_value) * fine_spacing[2];

            Real rx = (x - problo[0]) / coarse_dx[0] - half_value;
            Real ry = (y - problo[1]) / coarse_dx[1] - half_value;
            Real rz = (z - problo[2]) / coarse_dx[2] - half_value;

            rx = amrex::max(Real(0), amrex::min(rx, Real(nx-1)));
            ry = amrex::max(Real(0), amrex::min(ry, Real(ny-1)));
            rz = amrex::max(Real(0), amrex::min(rz, Real(nz-1)));

            int ic = static_cast<int>(amrex::Math::floor(rx));
            int jc = static_cast<int>(amrex::Math::floor(ry));
            int kc = static_cast<int>(amrex::Math::floor(rz));

            Real tx = rx - ic;
            Real ty = ry - jc;
            Real tz = rz - kc;

            if (ic == nx-1) tx = Real(0);
            if (jc == ny-1) ty = Real(0);
            if (kc == nz-1) tz = Real(0);


            arr(i,j,k,0) = blend_eight_corners(air_density_ptr,   ic,jc,kc, tx,ty,tz, nx,ny,nz);
            arr(i,j,k,1) = blend_eight_corners(potential_temp_ptr, ic,jc,kc, tx,ty,tz, nx,ny,nz);
            arr(i,j,k,2) = blend_eight_corners(xvel_dev_ptr,  ic,jc,kc, tx,ty,tz, nx,ny,nz);
            arr(i,j,k,3) = blend_eight_corners(yvel_dev_ptr,  ic,jc,kc, tx,ty,tz, nx,ny,nz);
            arr(i,j,k,4) = blend_eight_corners(zvel_dev_ptr,  ic,jc,kc, tx,ty,tz, nx,ny,nz);
            arr(i,j,k,5) = blend_eight_corners(vapor_mix_ptr,  ic,jc,kc, tx,ty,tz, nx,ny,nz);
            arr(i,j,k,6) = blend_eight_corners(cloud_mix_ptr,  ic,jc,kc, tx,ty,tz, nx,ny,nz);
            arr(i,j,k,7) = blend_eight_corners(rain_mix_ptr,  ic,jc,kc, tx,ty,tz, nx,ny,nz);

        });
    }
}

void
BuildPerturbationFields (const MultiFab& mf_fine_background,
                    MultiFab& conserved_offset,
                    MultiFab& xvel_pert_mf,
                    MultiFab& yvel_pert_mf,
                    MultiFab& zvel_pert_mf,
                    const int n_wet_vars)
{

    for (MFIter mfi(conserved_offset, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();

        auto const& fine_background_arr  = mf_fine_background.const_array(mfi);
        auto const& conserved_offset_arr = conserved_offset.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real cell_air_density   = fine_background_arr(i,j,k,0);
            Real cell_potential_temp = fine_background_arr(i,j,k,1);
            Real cell_vapor_mix    = fine_background_arr(i,j,k,5);
            Real cell_cloud_mix    = fine_background_arr(i,j,k,6);
            Real cell_rain_mix = fine_background_arr(i,j,k,7);
            conserved_offset_arr(i,j,k,ConsDensity_comp)      = cell_air_density;
            conserved_offset_arr(i,j,k,RhoPotTemp_comp) = cell_air_density*cell_potential_temp;
            if (n_wet_vars > 0) conserved_offset_arr(i,j,k,RhoMoist1_comp)  = std::max(cell_air_density*cell_vapor_mix,0.0_rt);
            if (n_wet_vars > 1) conserved_offset_arr(i,j,k,RhoMoist2_comp)  = std::max(cell_air_density*cell_cloud_mix,0.0_rt);
            if (n_wet_vars > 2) conserved_offset_arr(i,j,k,RhoMoist3_comp)  = std::max(cell_air_density*cell_rain_mix,0.0_rt);
        });
    }

    for (MFIter mfi(xvel_pert_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const& uface = xvel_pert_mf.array(mfi);
        auto const& cc    = mf_fine_background.const_array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            uface(i,j,k) = half_value * (cc(i-1,j,k,2) + cc(i,j,k,2));
        });
    }

    for (MFIter mfi(yvel_pert_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const& v_face_mid = yvel_pert_mf.array(mfi);
        auto const& cc    = mf_fine_background.const_array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            v_face_mid(i,j,k) = half_value * (cc(i,j-1,k,3) + cc(i,j,k,3));
        });
    }

    for (MFIter mfi(zvel_pert_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const& z_face_arr = zvel_pert_mf.array(mfi);
        auto const& cc    = mf_fine_background.const_array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            z_face_arr(i,j,k) = half_value * (cc(i,j,k-1,4) + cc(i,j,k,4));
        });
    }
}

void
AddScaledDeviationToState (MultiFab& mf_fine_background,
                 const MultiFab& mf_cc_perturbation,
                 const Real& ensemble_perturb_amplitude)
{
    const int ncomp = mf_fine_background.nComp();

    AMREX_ALWAYS_ASSERT(mf_cc_perturbation.nComp() == ncomp);

    GpuArray<Real, 8> comp_amplitudes_dev;
    for (int n = 0; n < ncomp; ++n) {
        comp_amplitudes_dev[n] = default_comp_amplitudes[n];
    }

    for (MFIter mfi(mf_fine_background, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();

        auto const& bg   = mf_fine_background.array(mfi);
        auto const& disturb_view = mf_cc_perturbation.const_array(mfi);

        amrex::ParallelFor(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            Real local_amplitude = ensemble_perturb_amplitude*comp_amplitudes_dev[n]*std::abs(bg(i,j,k,n));
            bg(i,j,k,n) += local_amplitude*disturb_view(i,j,k,n);
        });
    }
}

void
ATMSIM::build_ensemble_base_state (int lev,
                                           MultiFab& mf_cc_perturbation,
                                           MultiFab& conserved_offset,
                                           MultiFab& xvel_pert_mf,
                                           MultiFab& yvel_pert_mf,
                                           MultiFab& zvel_pert_mf)
{

    ignore_unused(lev);
    int coarse_cells_x, coarse_cells_y, coarse_cells_z, crse_grow_width, coarse_comp_count;
    Vector<Vector<Real>> coarse_samples;
    std::array<Real,3> ext_domain_lo, ext_domain_hi;

    Vector<Real> data_air_density, data_potential_temp, data_vel_x, data_vel_y, data_vel_z;
    Vector<Real> data_vapor_mix, data_cloud_mix, data_rain_mix;

    LoadBinaryBackgroundFile(solveConfig.coarse_base_state_file,
                       coarse_cells_x, coarse_cells_y, coarse_cells_z, crse_grow_width, coarse_comp_count,
                       ext_domain_lo, ext_domain_hi,
                       data_air_density, data_potential_temp,
                       data_vel_x, data_vel_y, data_vel_z,
                       data_vapor_mix, data_cloud_mix, data_rain_mix);

    Geometry& geom_fine = geom[0];
    MultiFab mf_fine_background;
    const MultiFab& src = vars_next[0][0];
    int ncomp = 8;
    mf_fine_background.define(src.boxArray(), src.DistributionMap(),
                      ncomp, src.nGrow());

    ResampleCoarseOntoFineGrid(data_air_density, data_potential_temp,
                        data_vel_x, data_vel_y, data_vel_z,
                        data_vapor_mix, data_cloud_mix, data_rain_mix,
                        coarse_cells_x, coarse_cells_y, coarse_cells_z,
                        ext_domain_lo, ext_domain_hi,
                        mf_fine_background,
                        geom_fine);


    Vector<std::string> varnames = {"density","pottemp", "x_velocity","y_velocity","z_velocity", "qv", "qc", "qrain"};

    ApplyZeroGradientBCs(geom_fine, mf_fine_background);
    AddScaledDeviationToState(mf_fine_background, mf_cc_perturbation, solveConfig.ensemble_perturb_amplitude);
    ApplyZeroGradientBCs(geom_fine, mf_fine_background);

    bool moisture_active = (solveConfig.moist_physics_kind != MoistureScheme::None);
    int n_wet_vars = 0;
    if (moisture_active) {
        n_wet_vars = micro->Get_Field_Moist_Size();
    }

    BuildPerturbationFields(mf_fine_background, conserved_offset, xvel_pert_mf, yvel_pert_mf, zvel_pert_mf, n_wet_vars);
}
