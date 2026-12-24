AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void getDensityDiffusivity (int i, int j, int k,
                  amrex::Real& rhoDiffusivity_lo, amrex::Real& densityDiffusivity_hi,
                  const amrex::Array4<const amrex::Real>& cell_values,
                  const amrex::Array4<const amrex::Real>& visc_turb,
                  amrex::Real molecular_diffusivity,
                  int turb_visc_comp,
                  bool const_diff_mode, bool turbulence_on)
{
    if (const_diff_mode && turbulence_on) {
        rhoDiffusivity_lo = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) ) * molecular_diffusivity
                    + half_value * ( visc_turb(i,j,k  , turb_visc_comp)
                               + visc_turb(i,j,k-1, turb_visc_comp) );
        densityDiffusivity_hi = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k+1,ConsDensity_comp) ) * molecular_diffusivity
                    + half_value * ( visc_turb(i,j,k  , turb_visc_comp)
                               + visc_turb(i,j,k+1, turb_visc_comp) );
    }
    else if (turbulence_on)
    {
        rhoDiffusivity_lo = molecular_diffusivity
                    + half_value * ( visc_turb(i,j,k  , turb_visc_comp)
                               + visc_turb(i,j,k-1, turb_visc_comp) );
        densityDiffusivity_hi =  molecular_diffusivity
                    + half_value * ( visc_turb(i,j,k  , turb_visc_comp)
                               + visc_turb(i,j,k+1, turb_visc_comp) );
    }
    else if (const_diff_mode)
    {
        rhoDiffusivity_lo = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) ) * molecular_diffusivity;
        densityDiffusivity_hi = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k+1,ConsDensity_comp) ) * molecular_diffusivity;
    }
    else
    {
        rhoDiffusivity_lo = molecular_diffusivity;
        densityDiffusivity_hi = molecular_diffusivity;
    }
}
