#include <ATMSIM_TerrainGeometry.H>
#include <ATMSIM_Utils.H>
#include <AMReX_ParmParse.H>
#include <AtmSim_NumConst.H>
#include <AtmSim_Interpolation_1D.H>
#include <AtmSim_GridUtils.H>
#include <cmath>

using namespace amrex;

void
build_z_levels (Vector<Vector<Real>>& level_heights_stag,
              Vector<Vector<Real>>& stretch_dz_host,
              Vector<Gpu::DeviceVector<Real>>& stretch_dz_dev,
              Vector<Geometry> const& geom,
              Vector<IntVect> const& ref_ratio,
              const Real grid_expansion_ratio,
              const Real dz0)
{
    int max_level = level_heights_stag.size()-1;

    for (int lev = 0; lev <= max_level; lev++)
    {
        auto dx = geom[lev].CellSizeArray();
        const Box& domain = geom[lev].Domain();
        int nz = domain.length(2);

        level_heights_stag[lev].resize(nz+1);

        stretch_dz_host[lev].resize(domain.length(2));

        if (grid_expansion_ratio == 0 && !(dz0 > 0)) {
            const Real domain_bottom = geom[lev].ProbLo(2);
            for (int k = 0; k < nz+1; k++)
            {
                level_heights_stag[lev][k] = domain_bottom + k * dx[2];
            }
            for (int k = 0; k < nz; k++)
            {
                stretch_dz_host[lev][k] = dx[2];
            }
        } else if (lev == 0 && grid_expansion_ratio == 0) {
#ifdef AMREX_USE_FLOAT
            const Real tol = Real(1.e-4);
#else
            const Real tol = Real(1.e-8);
#endif
            const Real domain_bottom = geom[lev].ProbLo(2);
            const Real depth = geom[lev].ProbHi(2) - domain_bottom;
            const atmsim_grid_utils::StretchSpec gs =
                atmsim_grid_utils::build_stretched_levels(level_heights_stag[lev], dz0, depth, tol);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gs.converged,
                "Newton iterations to determine the grid stretching factor failed!\n");
            if (gs.uniform) {
                Print() << "Note: sim.initial_dz = " << dz0 << " is no thinner than the uniform "
                        << "spacing, so the vertical grid is uniform with dz = " << gs.dz0 << std::endl;
            }
            Print() << "Building a stretched grid with dz0: " << gs.dz0
                    << " and stretching factor: " << gs.ratio << std::endl;

            Print() << "Stretched grid levels at level : " << lev << " is " <<  domain_bottom;
            for (int k = 0; k < nz+1; k++)
            {
                level_heights_stag[lev][k] += domain_bottom;
                if (k > 0) {
                    stretch_dz_host[lev][k-1] = level_heights_stag[lev][k] - level_heights_stag[lev][k-1];
                    Print() << " " << level_heights_stag[lev][k];
                }
            }
            Print() << std::endl;
        } else if (lev == 0) {
            const Real domain_bottom = geom[lev].ProbLo(2);
            level_heights_stag[lev][0] = domain_bottom;
            Real dz = dz0;
            Print() << "Stretched grid levels at level : " << lev << " is " <<  domain_bottom;
            for (int k = 1; k < nz+1; k++)
            {
                stretch_dz_host[lev][k-1] = dz;
                level_heights_stag[lev][k] = level_heights_stag[lev][k-1] + dz;
                Print() << " " << level_heights_stag[lev][k];
                dz *= grid_expansion_ratio;
            }
            Print() << std::endl;
        } else if (lev > 0) {
            int rr = ref_ratio[lev-1][2];
            refine_profile_1d(level_heights_stag[lev], level_heights_stag[lev-1], rr, false);
            for (int k = 0; k < nz; k++)
            {
                stretch_dz_host[lev][k] = (level_heights_stag[lev][k+1] - level_heights_stag[lev][k]);
            }
        }
    }

    ParmParse pp("sim");
    int n_terrain_levels = pp.countval("terrain_z_levels");
    if (n_terrain_levels > 0)
    {
        int nz = geom[0].Domain().length(2);
        if (n_terrain_levels != nz+1) {
            Print() << "You supplied " << n_terrain_levels << " staggered terrain_z_levels " << std::endl;
            Print() << "but n_cell+1 in the z-direction is " << nz+1 << std::endl;
            Abort("You must specify a level_height for every value of k");
        }

        if (grid_expansion_ratio > 0) {
            Print() << "Note: Found terrain_z_levels, ignoring grid_expansion_ratio" << std::endl;
        } else if (dz0 > 0) {
            Print() << "Note: Found terrain_z_levels, ignoring initial_dz" << std::endl;
        }

        pp.getarr("terrain_z_levels", level_heights_stag[0], 0, nz+1);

        if (level_heights_stag[0][0] != geom[0].ProbLo(2)) {
            Abort("sim.terrain_z_levels must start at geometry.prob_lo[2] = " +
                  std::to_string(geom[0].ProbLo(2)) + ", not at " +
                  std::to_string(level_heights_stag[0][0]));
        }

        for (int lev = 1; lev <= max_level; lev++) {
            int rr = ref_ratio[lev-1][2];
            refine_profile_1d(level_heights_stag[lev], level_heights_stag[lev-1], rr, false);
        }

        for (int lev = 0; lev <= max_level; lev++) {
            int zlev_count = level_heights_stag[lev].size();
            for (int k = 0; k < zlev_count-1; k++)
            {
                stretch_dz_host[lev][k] = (level_heights_stag[lev][k+1] - level_heights_stag[lev][k]);
            }
        }
    }

    for (int lev = 0; lev <= max_level; lev++) {
        stretch_dz_dev[lev].resize(stretch_dz_host[lev].size());
        Gpu::copy(Gpu::hostToDevice, stretch_dz_host[lev].begin(), stretch_dz_host[lev].end(), stretch_dz_dev[lev].begin());
    }
}

void
refresh_stretched_dz (int lev,
                     Vector<Vector<Real>> const& level_heights_stag,
                     Vector<Vector<Real>>& stretch_dz_host,
                     Vector<Gpu::DeviceVector<Real>>& stretch_dz_dev)
{
    AMREX_ALWAYS_ASSERT(lev < static_cast<int>(level_heights_stag.size()));
    AMREX_ALWAYS_ASSERT(lev < static_cast<int>(stretch_dz_host.size()));
    AMREX_ALWAYS_ASSERT(lev < static_cast<int>(stretch_dz_dev.size()));

    const int nz = static_cast<int>(level_heights_stag[lev].size()) - 1;
    AMREX_ALWAYS_ASSERT(nz > 0);

    stretch_dz_host[lev].resize(nz);
    for (int k = 0; k < nz; k++) {
        stretch_dz_host[lev][k] = level_heights_stag[lev][k+1] - level_heights_stag[lev][k];
    }

    stretch_dz_dev[lev].resize(nz);
    Gpu::copy(Gpu::hostToDevice, stretch_dz_host[lev].begin(), stretch_dz_host[lev].end(),
              stretch_dz_dev[lev].begin());
}
