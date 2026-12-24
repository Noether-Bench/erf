#include <AtmSim_NumericalDiffusion.H>

using namespace amrex;

void
FifthOrderDiffusion_Scal (const Box& bx,
                         const int  start_comp,
                         const int  num_comp,
                         const double dt,
                         const Real numeric_mixing_coeff,
                         const Array4<const Real>& primvar_src,
                         const Array4<const Real>& cell_values,
                         const Array4<      Real>& rhs,
                         const Array4<const Real>& mapfac_x_arr,
                         const Array4<const Real>& mapfac_y_arr)
{
    BL_PROFILE_VAR("FifthOrderDiffusion_Scal()",FifthOrderDiffusion_Scal);

    Real diff_rate = numeric_mixing_coeff / (two * static_cast<Real>(dt));

    ParallelFor(bx, num_comp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int m) noexcept
    {
        int n   = start_comp + m;
        int nm1 = (n==0) ? 0 : n - 1;
        Real density_x_low = (n==0) ? one : half_value * ( cell_values(i-1,j,k,ConsDensity_comp) + cell_values(i  ,j,k,ConsDensity_comp) );
        Real xface_flux_lo = density_x_low * calc_five_point_interp(primvar_src(i+2,j,k,nm1), primvar_src(i+1,j,k,nm1),
                                                          primvar_src(i  ,j,k,nm1), primvar_src(i-1,j,k,nm1),
                                                          primvar_src(i-2,j,k,nm1), primvar_src(i-3,j,k,nm1));
        if ( (xface_flux_lo * (primvar_src(i,j,k,nm1) - primvar_src(i-1,j,k,nm1)) ) < zero) xface_flux_lo = zero;


        Real density_x_high = (n==0) ? one : half_value * ( cell_values(i+1,j,k,ConsDensity_comp) + cell_values(i  ,j,k,ConsDensity_comp) );
        Real xface_flux_hi = density_x_high * calc_five_point_interp(primvar_src(i+3,j,k,nm1), primvar_src(i+2,j,k,nm1),
                                                          primvar_src(i+1,j,k,nm1), primvar_src(i  ,j,k,nm1),
                                                          primvar_src(i-1,j,k,nm1), primvar_src(i-2,j,k,nm1));
        if ( (xface_flux_hi * (primvar_src(i+1,j,k,nm1) - primvar_src(i,j,k,nm1)) ) < zero) xface_flux_hi = zero;


        Real density_y_low = (n==0) ? one : half_value * ( cell_values(i,j-1,k,ConsDensity_comp) + cell_values(i,j  ,k,ConsDensity_comp) );
        Real yface_flux_lo = density_y_low * calc_five_point_interp(primvar_src(i,j+2,k,nm1), primvar_src(i,j+1,k,nm1),
                                                          primvar_src(i,j  ,k,nm1), primvar_src(i,j-1,k,nm1),
                                                          primvar_src(i,j-2,k,nm1), primvar_src(i,j-3,k,nm1));
        if ( (yface_flux_lo * (primvar_src(i,j,k,nm1) - primvar_src(i,j-1,k,nm1)) ) < zero) yface_flux_lo = zero;


        Real density_y_high = (n==0) ? one : half_value * ( cell_values(i,j+1,k,ConsDensity_comp) + cell_values(i,j  ,k,ConsDensity_comp) );
        Real yface_flux_hi = density_y_high * calc_five_point_interp(primvar_src(i,j+3,k,nm1), primvar_src(i,j+2,k,nm1),
                                                          primvar_src(i,j+1,k,nm1), primvar_src(i,j  ,k,nm1),
                                                          primvar_src(i,j-1,k,nm1), primvar_src(i,j-2,k,nm1));
        if ( (yface_flux_hi * (primvar_src(i,j+1,k,nm1) - primvar_src(i,j,k,nm1)) ) < zero) yface_flux_hi = zero;


        rhs(i,j,k,n) += diff_rate * ( mapfac_x_arr(i,j,0) * (xface_flux_hi - xface_flux_lo)
                                  +mapfac_y_arr(i,j,0) * (yface_flux_hi - yface_flux_lo) );
    });
}

void
FifthOrderDiffusion_Xmom (const Box& bx,
                         const double dt,
                         const Real numeric_mixing_coeff,
                         const Array4<const Real>& primvar_src,
                         const Array4<const Real>& cell_values,
                         const Array4<      Real>& rhs,
                         const Array4<const Real>& mapfac_x_arr,
                         const Array4<const Real>& mapfac_y_arr)
{
    BL_PROFILE_VAR("FifthOrderDiffusion_Xmom()",FifthOrderDiffusion_Xmom);

    Real diff_rate = numeric_mixing_coeff / (two * static_cast<Real>(dt));

    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real density_x_low = cell_values(i-1,j,k,ConsDensity_comp);
        Real xface_flux_lo = density_x_low * calc_five_point_interp(primvar_src(i+2,j,k), primvar_src(i+1,j,k),
                                                          primvar_src(i  ,j,k), primvar_src(i-1,j,k),
                                                          primvar_src(i-2,j,k), primvar_src(i-3,j,k));
        if ( (xface_flux_lo * (primvar_src(i,j,k) - primvar_src(i-1,j,k)) ) < zero) xface_flux_lo = zero;


        Real density_x_high = cell_values(i  ,j,k,ConsDensity_comp);
        Real xface_flux_hi = density_x_high * calc_five_point_interp(primvar_src(i+3,j,k), primvar_src(i+2,j,k),
                                                          primvar_src(i+1,j,k), primvar_src(i  ,j,k),
                                                          primvar_src(i-1,j,k), primvar_src(i-2,j,k));
        if ( (xface_flux_hi * (primvar_src(i+1,j,k) - primvar_src(i,j,k)) ) < zero) xface_flux_hi = zero;


        Real density_y_low = fourth * ( cell_values(i  ,j  ,k,ConsDensity_comp) + cell_values(i-1,j  ,k,ConsDensity_comp)
                               + cell_values(i  ,j-1,k,ConsDensity_comp) + cell_values(i-1,j-1,k,ConsDensity_comp) );
        Real yface_flux_lo = density_y_low * calc_five_point_interp(primvar_src(i,j+2,k), primvar_src(i,j+1,k),
                                                          primvar_src(i,j  ,k), primvar_src(i,j-1,k),
                                                          primvar_src(i,j-2,k), primvar_src(i,j-3,k));
        if ( (yface_flux_lo * (primvar_src(i,j,k) - primvar_src(i,j-1,k)) ) < zero) yface_flux_lo = zero;


        Real density_y_high = fourth * ( cell_values(i  ,j  ,k,ConsDensity_comp) + cell_values(i-1,j  ,k,ConsDensity_comp)
                               + cell_values(i  ,j+1,k,ConsDensity_comp) + cell_values(i-1,j+1,k,ConsDensity_comp) );
        Real yface_flux_hi = density_y_high * calc_five_point_interp(primvar_src(i,j+3,k), primvar_src(i,j+2,k),
                                                          primvar_src(i,j+1,k), primvar_src(i,j  ,k),
                                                          primvar_src(i,j-1,k), primvar_src(i,j-2,k));
        if ( (yface_flux_hi * (primvar_src(i,j+1,k) - primvar_src(i,j,k)) ) < zero) yface_flux_hi = zero;


        rhs(i,j,k,0) += diff_rate * ( mapfac_x_arr(i,j,0) * (xface_flux_hi - xface_flux_lo)
                                  +mapfac_y_arr(i,j,0) * (yface_flux_hi - yface_flux_lo) );
    });
}


void
FifthOrderDiffusion_Ymom (const Box& bx,
                         const double dt,
                         const Real numeric_mixing_coeff,
                         const Array4<const Real>& primvar_src,
                         const Array4<const Real>& cell_values,
                         const Array4<      Real>& rhs,
                         const Array4<const Real>& mapfac_x_arr,
                         const Array4<const Real>& mapfac_y_arr)
{
    BL_PROFILE_VAR("FifthOrderDiffusion_Ymom()",FifthOrderDiffusion_Ymom);

    Real diff_rate = numeric_mixing_coeff / (two * static_cast<Real>(dt));

    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        Real density_x_low = fourth * ( cell_values(i  ,j  ,k,ConsDensity_comp) + cell_values(i  ,j-1,k,ConsDensity_comp)
                               + cell_values(i-1,j  ,k,ConsDensity_comp) + cell_values(i-1,j-1,k,ConsDensity_comp) );
        Real xface_flux_lo = density_x_low * calc_five_point_interp(primvar_src(i+2,j,k), primvar_src(i+1,j,k),
                                                          primvar_src(i  ,j,k), primvar_src(i-1,j,k),
                                                          primvar_src(i-2,j,k), primvar_src(i-3,j,k));
        if ( (xface_flux_lo * (primvar_src(i,j,k) - primvar_src(i-1,j,k)) ) < zero) xface_flux_lo = zero;


        Real density_x_high = fourth * ( cell_values(i  ,j  ,k,ConsDensity_comp) + cell_values(i  ,j-1,k,ConsDensity_comp)
                               + cell_values(i+1,j  ,k,ConsDensity_comp) + cell_values(i+1,j-1,k,ConsDensity_comp) );
        Real xface_flux_hi = density_x_high * calc_five_point_interp(primvar_src(i+3,j,k), primvar_src(i+2,j,k),
                                                          primvar_src(i+1,j,k), primvar_src(i  ,j,k),
                                                          primvar_src(i-1,j,k), primvar_src(i-2,j,k));
        if ( (xface_flux_hi * (primvar_src(i+1,j,k) - primvar_src(i,j,k)) ) < zero) xface_flux_hi = zero;


        Real density_y_low = cell_values(i,j-1,k,ConsDensity_comp);
        Real yface_flux_lo = density_y_low * calc_five_point_interp(primvar_src(i,j+2,k), primvar_src(i,j+1,k),
                                                          primvar_src(i,j  ,k), primvar_src(i,j-1,k),
                                                          primvar_src(i,j-2,k), primvar_src(i,j-3,k));
        if ( (yface_flux_lo * (primvar_src(i,j,k) - primvar_src(i,j-1,k)) ) < zero) yface_flux_lo = zero;


        Real density_y_high = cell_values(i,j  ,k,ConsDensity_comp);
        Real yface_flux_hi = density_y_high * calc_five_point_interp(primvar_src(i,j+3,k), primvar_src(i,j+2,k),
                                                          primvar_src(i,j+1,k), primvar_src(i,j  ,k),
                                                          primvar_src(i,j-1,k), primvar_src(i,j-2,k));
        if ( (yface_flux_hi * (primvar_src(i,j+1,k) - primvar_src(i,j,k)) ) < zero) yface_flux_hi = zero;


        rhs(i,j,k,0) += diff_rate * ( mapfac_x_arr(i,j,0) * (xface_flux_hi - xface_flux_lo)
                                  +mapfac_y_arr(i,j,0) * (yface_flux_hi - yface_flux_lo) );
    });
}
