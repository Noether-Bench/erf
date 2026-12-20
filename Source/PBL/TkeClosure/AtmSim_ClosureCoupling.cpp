#include "ATMSIM.H"

using namespace amrex;

void
ATMSIM::native_shoc_increments (int lev,
                                     MultiFab* cons,
                                     MultiFab* xvel,
                                     MultiFab* yvel,
                                     MultiFab* zvel,
                                     Real*  ,
                                     MultiFab* stress13_mf,
                                     MultiFab* stress23_mf,
                                     MultiFab* heat_flux_zface,
                                     MultiFab* vap_flux3,
                                     MultiFab* turbDiffusivity,
                                     MultiFab* z_phys_nd_given,
                                     const double& advance_timestep)
{
    AMREX_ALWAYS_ASSERT(shoc_level_drivers[lev]);
    shoc_level_drivers[lev]->advance(*cons, *xvel, *yvel, *zvel,
                                     stress13_mf, stress23_mf, heat_flux_zface, vap_flux3, turbDiffusivity,
                                     *z_phys_nd_given, Geom(lev), advance_timestep,
                                     mapfac[lev][MapFactorField::m_x].get(),
                                     mapfac[lev][MapFactorField::m_y].get());
}
