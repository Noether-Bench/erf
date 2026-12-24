#include <ATMSIM_Utils.H>
#include <AtmSim_IndexMap.H>

using namespace amrex;

void
Mean_Vel_atCC (double implicit_timestep,
                   double& t_avg_count,
                   MultiFab* vel_time_mean,
                   MultiFab& xvel,
                   MultiFab& yvel,
                   MultiFab& zvel)
{
    t_avg_count += implicit_timestep;

    Real dt = static_cast<Real>(implicit_timestep);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(*(vel_time_mean),TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.tilebox();

        const Array4<Real>& velx = xvel.array(mfi);
        const Array4<Real>& vely = yvel.array(mfi);
        const Array4<Real>& velz = zvel.array(mfi);

        Array4<Real> vel_time_integral_view = vel_time_mean->array(mfi);

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            Real x_vel_cc = half_value * ( velx(i,j,k) + velx(i+1,j  ,k  ) );
            Real y_vel_cc = half_value * ( vely(i,j,k) + vely(i  ,j+1,k  ) );
            Real z_vel_cc = half_value * ( velz(i,j,k) + velz(i  ,j  ,k+1) );
            Real wind_mag_cc = std::sqrt(x_vel_cc*x_vel_cc + y_vel_cc*y_vel_cc + z_vel_cc*z_vel_cc);
            vel_time_integral_view(i,j,k,0) += x_vel_cc * dt;
            vel_time_integral_view(i,j,k,1) += y_vel_cc * dt;
            vel_time_integral_view(i,j,k,2) += z_vel_cc * dt;
            vel_time_integral_view(i,j,k,3) += wind_mag_cc * dt;
        });
    }
}

void
Accumulate_Window_Means (double implicit_timestep,
                           double& t_mean_count,
                           MultiFab* interval_averages,
                           MultiFab& xvel,
                           MultiFab& yvel,
                           MultiFab& zvel,
                           MultiFab& cons)
{
    AMREX_ALWAYS_ASSERT(interval_averages != nullptr);

    t_mean_count += implicit_timestep;
    const Real dt = static_cast<Real>(implicit_timestep);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*interval_averages, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const Array4<const Real>& u = xvel.const_array(mfi);
        const Array4<const Real>& v = yvel.const_array(mfi);
        const Array4<const Real>& w = zvel.const_array(mfi);
        const Array4<const Real>& state = cons.const_array(mfi);
        const Array4<Real>& mean = interval_averages->array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real x_vel_cc = Real(0.5) * (u(i,j,k) + u(i+1,j,k));
            const Real y_vel_cc = Real(0.5) * (v(i,j,k) + v(i,j+1,k));
            const Real z_vel_cc = Real(0.5) * (w(i,j,k) + w(i,j,k+1));
            const Real pottemp = state(i,j,k,RhoPotTemp_comp) / state(i,j,k,ConsDensity_comp);

            mean(i,j,k,0) += x_vel_cc * dt;
            mean(i,j,k,1) += y_vel_cc * dt;
            mean(i,j,k,2) += z_vel_cc * dt;
            mean(i,j,k,3) += pottemp * dt;
            mean(i,j,k,4) += x_vel_cc * x_vel_cc * dt;
            mean(i,j,k,5) += y_vel_cc * y_vel_cc * dt;
            mean(i,j,k,6) += z_vel_cc * z_vel_cc * dt;
            mean(i,j,k,7) += x_vel_cc * z_vel_cc * dt;
            mean(i,j,k,8) += y_vel_cc * z_vel_cc * dt;
            mean(i,j,k,9) += z_vel_cc * pottemp * dt;
        });
    }
}
