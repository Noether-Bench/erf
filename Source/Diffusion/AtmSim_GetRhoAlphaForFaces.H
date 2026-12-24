AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void getDensityDiffusivityForFaces (int i, int j, int k, int ioff, int joff,
                  amrex::Real& rhoDiffusivity_lo, amrex::Real& densityDiffusivity_hi,
                  const amrex::Array4<const amrex::Real>& cell_values,
                  const amrex::Array4<const amrex::Real>& visc_turb,
                  const amrex::Real visc_eff,
                  bool const_diff_mode, bool turbulence_on,
                  const int turbulent_comp = EddyCoeffIds::Viscosity_v)
{
    if (const_diff_mode && turbulence_on) {
        rhoDiffusivity_lo = fourth * ( cell_values(i,j,k  ,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k  ,ConsDensity_comp       )
                               + cell_values(i,j,k-1,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k-1,ConsDensity_comp       ) ) * visc_eff
                    + fourth * (   visc_turb(i,j,k  ,turbulent_comp) +   visc_turb(i-ioff,j-joff,k  ,turbulent_comp)
                               +   visc_turb(i,j,k-1,turbulent_comp) +   visc_turb(i-ioff,j-joff,k-1,turbulent_comp) );
        densityDiffusivity_hi = fourth * ( cell_values(i,j,k  ,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k  ,ConsDensity_comp       )
                               + cell_values(i,j,k+1,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k+1,ConsDensity_comp       ) ) * visc_eff
                    + fourth * (   visc_turb(i,j,k  ,turbulent_comp) +   visc_turb(i-ioff,j-joff,k  ,turbulent_comp)
                               +   visc_turb(i,j,k+1,turbulent_comp) +   visc_turb(i-ioff,j-joff,k+1,turbulent_comp) );
    }
    else if (turbulence_on)
    {
        rhoDiffusivity_lo = visc_eff
                    + fourth * (   visc_turb(i,j,k  ,turbulent_comp) +   visc_turb(i-ioff,j-joff,k  ,turbulent_comp)
                               +   visc_turb(i,j,k-1,turbulent_comp) +   visc_turb(i-ioff,j-joff,k-1,turbulent_comp) );
        densityDiffusivity_hi = visc_eff
                    + fourth * (   visc_turb(i,j,k  ,turbulent_comp) +   visc_turb(i-ioff,j-joff,k  ,turbulent_comp)
                               +   visc_turb(i,j,k+1,turbulent_comp) +   visc_turb(i-ioff,j-joff,k+1,turbulent_comp) );
    }
    else if (const_diff_mode)
    {
        rhoDiffusivity_lo = fourth * ( cell_values(i,j,k  ,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k  ,ConsDensity_comp       )
                               + cell_values(i,j,k-1,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k-1,ConsDensity_comp       ) ) * visc_eff;
        densityDiffusivity_hi = fourth * ( cell_values(i,j,k  ,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k  ,ConsDensity_comp       )
                               + cell_values(i,j,k+1,ConsDensity_comp       ) + cell_values(i-ioff,j-joff,k+1,ConsDensity_comp       ) ) * visc_eff;
    }
    else
    {
        rhoDiffusivity_lo = visc_eff;
        densityDiffusivity_hi = visc_eff;
    }
}
