#include "AtmSim_LsmSourceGitHash.H"

#include <AMReX_buildInfo.H>

const char*
LandModelGitHash ()
{
#if defined(ATMSIM_LSM_GIT_HASH)
    return ATMSIM_LSM_GIT_HASH;
#else
    return amrex::buildInfoGetGitHash(3);
#endif
}
