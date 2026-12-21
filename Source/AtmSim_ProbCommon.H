#ifndef ATMSIM_PROBCOMMON_H_
#define ATMSIM_PROBCOMMON_H_

#include <algorithm>
#include <cmath>

#include <AMReX_ParmParse.H>
#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Reduce.H>

#include "AtmSim_StateData.H"
#include "AtmSim_NumConst.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_HSEUtils.H"
#include "AtmSim_GridUtils.H"
#include "ATMSIM_HorizontalTiles.H"
#include "AtmSim_ColumnBands.H"
#include "ATMSIM_TerrainFileChecks.H"


struct ReferenceValues {
    amrex::Real ref_density = one;
    amrex::Real T_0 = amrex::Real(300.0);
};

void
init_user_terrain (const amrex::Geometry& geom,
                        amrex::FArrayBox& terrain_height_fab,
                        const double& time);

class ProblemSetup
{
public:

    virtual ~ProblemSetup () = default;

    virtual void
    atmsim_init_hydrostatic_dry_density (amrex::MultiFab&  ,
                           std::unique_ptr<amrex::MultiFab>&  ,
                           std::unique_ptr<amrex::MultiFab>&  ,
                           amrex::Geometry const&  ,
                           const amrex::Vector<amrex::Real>&  ,
                           bool  , bool  ,
                           amrex::Real  )
    {
        amrex::Print() << "Hydrostatically balanced density was NOT set"
            << " -- an appropriate startup_mode should probably have been specified"
            << " (e.g., sounding_file, MESOInput, or PreprocFiles)"
            << std::endl;
        amrex::Error("Should never call this version of atmsim_init_hydrostatic_dry_density for "+name()+" problem");
    }

    virtual void
    atmsim_init_hydrostatic_const_density (amrex::MultiFab&  )
    {
        amrex::Error("Should never call this version of atmsim_init_hydrostatic_const_density for "+name()+" problem");
    }

    virtual void
    atmsim_init_hydrostatic_const_density_theta (amrex::MultiFab&  , amrex::MultiFab&  ,
                                    amrex::MultiFab&  , amrex::MultiFab&  ,
                                    amrex::MultiFab&  , amrex::Real  )
    {
        amrex::Error("Should never call this version of atmsim_init_hydrostatic_const_density_theta for "+name()+" problem");
    }

    virtual void
    atmsim_init_hydrostatic_const_density_linear_theta (amrex::MultiFab&  , amrex::MultiFab&  ,
                                           amrex::MultiFab&  , amrex::MultiFab&  ,
                                           amrex::MultiFab&  , amrex::Real  ,
                                           std::unique_ptr<amrex::MultiFab>&  )
    {
        amrex::Error("Should never call this version of atmsim_init_hydrostatic_const_density_linear_theta for "+name()+" problem");
    }

    virtual void
    atmsim_init_hydrostatic_moist_density (amrex::MultiFab&  ,
                             std::unique_ptr<amrex::MultiFab>&  ,
                             amrex::Geometry const&  ,
                             const amrex::Vector<amrex::Real>&  ,
                             amrex::Real  )
    {

    }

    virtual void
    init_state_disturbance (const amrex::Box&   ,
                      amrex::Array4<amrex::Real const> const&  ,
                      amrex::Array4<amrex::Real      > const&  ,
                      amrex::Array4<amrex::Real      > const&  ,
                      amrex::Array4<amrex::Real      > const&  ,
                      amrex::Array4<amrex::Real const> const&  ,
                      amrex::Array4<amrex::Real const> const&  ,
                      amrex::Array4<amrex::Real const> const&  ,
                      amrex::GeometryData const&  ,
                      amrex::Array4<amrex::Real const> const&  ,
                      const SolverSettings&  , const int  )
    {
        amrex::Print() << "No perturbation to background fields supplied for "
            << name() << " problem" << std::endl;
    }

    virtual void
    init_velocity_disturbance (const amrex::Box&  ,
                           const amrex::Box&  ,
                           const amrex::Box&  ,
                           amrex::Array4<amrex::Real      > const&  ,
                           amrex::Array4<amrex::Real      > const&  ,
                           amrex::Array4<amrex::Real      > const&  ,
                           amrex::Array4<amrex::Real const> const&  ,
                           amrex::Array4<amrex::Real const> const&  ,
                           amrex::GeometryData const&  ,
                           amrex::Array4<amrex::Real const> const&  ,
                           amrex::Array4<amrex::Real const> const&  ,
                           const SolverSettings&  , const int  )
    {
        amrex::Print() << "No perturbation velocities supplied for " << name() << " problem" << std::endl;
    }

    virtual void
    refresh_thermal_sources (const double&  ,
                             amrex::MultiFab* src,
                             const amrex::Geometry&  ,
                             std::unique_ptr<amrex::MultiFab>&  ,
                             const amrex::Vector<amrex::Real>&  )
    {
        if (src->empty()) return;

        amrex::Warning("Temperature forcing not defined for "+name()+" problem");
        for ( amrex::MFIter mfi(*src, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            const auto &box = mfi.tilebox();
            const amrex::Array4<amrex::Real>& src_cell_view = src->array(mfi);
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                src_cell_view(i, j, k) = zero;
            });
        }
    }

    virtual void
    refresh_moisture_sources (const double&  ,
                             amrex::MultiFab* moist_tend_mf,
                             const amrex::Geometry&  ,
                             std::unique_ptr<amrex::MultiFab>&  ,
                             const amrex::Vector<amrex::Real>&  )
    {
        if (moist_tend_mf->empty()) return;

        amrex::Warning("Moisture forcing not defined for "+name()+" problem");
        for ( amrex::MFIter mfi(*moist_tend_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            const auto &box = mfi.tilebox();
            const amrex::Array4<amrex::Real>& moisture_source_arr = moist_tend_mf->array(mfi);
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                moisture_source_arr(i, j, k) = zero;
            });
        }
    }

    virtual void
    add_scalar_forcing (int  ,
                               const double&  ,
                               const amrex::MultiFab&  ,
                               amrex::MultiFab&  ,
                               const amrex::Geometry&  )
    {}

    virtual void
    add_momentum_forcing (int  ,
                                 const double&  ,
                                 const amrex::MultiFab&  ,
                                 const amrex::MultiFab&  ,
                                 const amrex::MultiFab&  ,
                                 const amrex::MultiFab&  ,
                                 amrex::MultiFab&  ,
                                 amrex::MultiFab&  ,
                                 amrex::MultiFab&  ,
                                 const amrex::Geometry&  )
    {}

    virtual void
    refresh_subsidence_velocity (const double&  ,
                         amrex::Vector<amrex::Real>& w_bar_prof,
                         amrex::Gpu::DeviceVector<amrex::Real>& dev_subsidence_w,
                         const amrex::MultiFab&  ,
                         const amrex::Geometry& geom,
                         std::unique_ptr<amrex::MultiFab>&  ,
                         const amrex::Vector<amrex::Real>&  )
    {
        if (w_bar_prof.empty()) return;

        amrex::Warning("Moisture forcing not defined for "+name()+" problem");

        const int khi              = geom.Domain().bigEnd()[2];
        for (int k = 0; k <= khi; k++)
        {
            w_bar_prof[k] = zero;
        }

        amrex::Gpu::copy(amrex::Gpu::hostToDevice, w_bar_prof.begin(), w_bar_prof.end(), dev_subsidence_w.begin());
    }

    virtual void
    refresh_geostrophic_wind (const double&  ,
                         amrex::Vector<amrex::Real>& geo_wind_u,
                         amrex::Gpu::DeviceVector<amrex::Real>& dev_geo_wind_u,
                         amrex::Vector<amrex::Real>& geo_wind_v,
                         amrex::Gpu::DeviceVector<amrex::Real>& dev_geo_wind_v,
                         const amrex::Geometry& geom,
                         std::unique_ptr<amrex::MultiFab>&  ,
                         const amrex::Vector<amrex::Real>&  )
    {
        if (geo_wind_u.empty()) return;

        amrex::Warning("Geostrophic wind profile not defined for "+name()+" problem");

        const int khi              = geom.Domain().bigEnd()[2];
        for (int k = 0; k <= khi; k++)
        {
            geo_wind_u[k] = zero;
            geo_wind_v[k] = zero;
        }

        amrex::Gpu::copy(amrex::Gpu::hostToDevice, geo_wind_u.begin(), geo_wind_u.end(), dev_geo_wind_u.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, geo_wind_v.begin(), geo_wind_v.end(), dev_geo_wind_v.begin());
    }

    void
    fill_building_surface (const amrex::Geometry& geom,
                          amrex::FArrayBox& building_surface_fab,
                          const double& time,
                          bool sync_periodic_nodes = true)
    {
        std::string fname;
        amrex::ParmParse pp("sim");
        auto file_given = pp.queryAdd("buildings_file_name",fname);

        if (file_given) {
            read_terrain_file(fname,false,geom,building_surface_fab,time,
                                 false,
                                 true);
        } else {
            init_user_terrain(geom, building_surface_fab, time);
        }

        if (sync_periodic_nodes) {
            sync_terrain_periodic_nodes(geom, building_surface_fab);
        }
    }


    void
    set_terrain_height (const amrex::Geometry& geom,
                          amrex::FArrayBox& terrain_height_fab,
                          const double& time)
    {
        amrex::ParmParse pp("sim");

        std::string terrain_nc_file;
        auto nc_file_given = pp.query("terrain_file_name_nc", terrain_nc_file);

        std::string fname, usgs_terrain_file;
        auto file_given      = pp.query("terrain_file_name",      fname);
        auto usgs_file_given = pp.query("terrain_file_name_USGS", usgs_terrain_file);

        if (nc_file_given) {
            amrex::Abort("ATMSIM must be compiled with ArrayFile support to use terrain_file_name_nc");
        } else if (file_given) {
            read_terrain_file(fname, false, geom, terrain_height_fab, time);

        } else if (usgs_file_given) {
            read_terrain_file(usgs_terrain_file, true, geom, terrain_height_fab, time);

        } else {
            init_user_terrain (geom, terrain_height_fab, time);
        }

        sync_terrain_periodic_nodes(geom, terrain_height_fab);
    }

    static void
    sync_terrain_periodic_nodes (const amrex::Geometry& geom,
                                   amrex::FArrayBox& terrain_height_fab)
    {
        const bool wrap_along_x = geom.isPeriodic(0);
        const bool wrap_along_y = geom.isPeriodic(1);
        if (!wrap_along_x && !wrap_along_y) { return; }

        const amrex::Box& domain = geom.Domain();
        const int ilo = domain.smallEnd(0); const int nx = domain.length(0);
        const int jlo = domain.smallEnd(1); const int ny = domain.length(1);

        const amrex::Box bx = terrain_height_fab.box();
        const auto blo = amrex::lbound(bx);
        const auto bhi = amrex::ubound(bx);
        amrex::Array4<amrex::Real> const& z_field_view = terrain_height_fab.array();

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            (!wrap_along_x || (blo.x <= ilo && bhi.x >= ilo+nx-1)) &&
            (!wrap_along_y || (blo.y <= jlo && bhi.y >= jlo+ny-1)),
            "sync_terrain_periodic_nodes: the terrain FArrayBox must hold every node of the domain in a periodic direction");

        amrex::Box surface_plane_box = bx & amrex::surroundingNodes(domain);
        surface_plane_box.setSmall(2, bx.smallEnd(2)); surface_plane_box.setBig(2, bx.smallEnd(2));
        if (!surface_plane_box.isEmpty()) {
            amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
            amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
            reduce_op.eval(surface_plane_box, reduce_data,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) -> amrex::GpuTuple<amrex::Real>
                {
                    int ii = (wrap_along_x) ? ilo + ((i-ilo) % nx + nx) % nx : i;
                    int jj = (wrap_along_y) ? jlo + ((j-jlo) % ny + ny) % ny : j;
                    return { (ii != i || jj != j) ? amrex::Math::abs(z_field_view(i,j,k) - z_field_view(ii,jj,k))
                                                  : amrex::Real(0.0) };
                });
            const amrex::Real max_diff = amrex::get<0>(reduce_data.value());
            static bool warning_printed = false;
            if (!warning_printed && max_diff > amrex::Real(0.1) * geom.CellSize(2)) {
                warning_printed = true;
                amrex::Print() << "WARNING: the terrain surface is not periodic in a periodic direction: "
                               << "a node on the high side of the domain differs from its image on the low "
                               << "side by up to " << max_diff << " m.  The low side is used for both, so the "
                               << "cells next to the high side see a step in the surface.\n";
            }
        }

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            int ii = (wrap_along_x) ? ilo + ((i-ilo) % nx + nx) % nx : i;
            int jj = (wrap_along_y) ? jlo + ((j-jlo) % ny + ny) % ny : j;
            if ((ii != i || jj != j) &&
                ii >= blo.x && ii <= bhi.x && jj >= blo.y && jj <= bhi.y) {
                z_field_view(i,j,k) = z_field_view(ii,jj,k);
            }
        });
    }

    virtual bool
    has_user_terrain ()
    {
        amrex::ParmParse pp("sim");
        std::string fname;
        if (pp.query("terrain_file_name_nc",   fname) ||
            pp.query("terrain_file_name",      fname) ||
            pp.query("terrain_file_name_USGS", fname)) {
            return true;
        }

        std::string terrain_kind = "None";
        amrex::ParmParse problem_parms("prob");
        problem_parms.query("terrain_kind", terrain_kind);
        return (terrain_kind != "None");
    }


    void
    read_terrain_file (const std::string& fname,
                         const bool is_gridded_table,
                         const amrex::Geometry& geom,
                         amrex::FArrayBox& terrain_height_fab,
                         const double&  ,
                         bool require_full_coverage = true,
                         bool zero_outside_extent = false)
    {
        const amrex::Array<bool,2> periodic{require_full_coverage && geom.isPeriodic(0),
                                            require_full_coverage && geom.isPeriodic(1)};
        const auto& table = atmsim_terrain_file::load_height_table(fname, is_gridded_table,
                                                              geom.ProbLoArray(), geom.ProbHiArray(),
                                                              require_full_coverage, periodic);
        const int nx = table.nx;
        const int ny = table.ny;
        const amrex::Vector<amrex::Real>& x_host_table = table.x;
        const amrex::Vector<amrex::Real>& y_host_table = table.y;
        const amrex::Vector<amrex::Real>& z_host_table = table.z;

        const int nz = nx * ny;
        const int x_table_count = is_gridded_table ? (nx * ny) : nx;

        amrex::Gpu::DeviceVector<amrex::Real> x_dev_table(x_table_count),y_dev_table(ny),z_dev_table(nz);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, x_host_table.begin(), x_host_table.end(), x_dev_table.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, y_host_table.begin(), y_host_table.end(), y_dev_table.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, z_host_table.begin(), z_host_table.end(), z_dev_table.begin());

        amrex::Real* x_dev_ptr = x_dev_table.data();
        amrex::Real* y_dev_ptr = y_dev_table.data();
        amrex::Real* z_dev_ptr = z_dev_table.data();

        auto dx = geom.CellSizeArray();
        auto domain_origin = geom.ProbLoArray();

        int ilo = geom.Domain().smallEnd(0);
        int jlo = geom.Domain().smallEnd(1);
        int klo = geom.Domain().smallEnd(2);
        int ihi = geom.Domain().bigEnd(0) + 1;
        int jhi = geom.Domain().bigEnd(1) + 1;

        amrex::Box zbx = terrain_height_fab.box();
        amrex::Array4<amrex::Real> const& z_field_view = terrain_height_fab.array();

        const bool wrap_along_x = periodic[0];
        const bool wrap_along_y = periodic[1];

        amrex::ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int  )
        {
            auto wrap = [] (int m, int mlo, int mhi) {
                const int n = mhi - mlo;
                return mlo + ((m - mlo) % n + n) % n;
            };
            int ii = wrap_along_x ? wrap(i,ilo,ihi) : amrex::min(amrex::max(i,ilo),ihi);
            int jj = wrap_along_y ? wrap(j,jlo,jhi) : amrex::min(amrex::max(j,jlo),jhi);

            amrex::Real node_x = domain_origin[0] + ii * dx[0];
            amrex::Real node_y = domain_origin[1] + jj * dx[1];
            amrex::Real x = node_x + amrex::Real(1e-3);
            amrex::Real y = node_y + amrex::Real(1e-3);

            if (zero_outside_extent) {
                const bool outside_x = nx > 1 && (node_x < x_dev_ptr[0] || node_x > x_dev_ptr[nx-1]);
                const bool outside_y = ny > 1 && (node_y < y_dev_ptr[0] || node_y > y_dev_ptr[ny-1]);
                if (outside_x || outside_y) {
                    z_field_view(i,j,klo) = amrex::Real(0.0);
                    return;
                }
            }

            int corner_index_11, corner_index_12, corner_index_21, corner_index_22;
            amrex::Real x1, x2, y1, y2;

            int x_table_index=-1;
            int y_table_index=-1;
            if (is_gridded_table) {

                bool y_bracket_found = false;
                for (int it = 0; it < ny && !y_bracket_found; it++) {
                    if (y_dev_ptr[it] > y) {
                        y_table_index = it-1; y_bracket_found = true;
                    }
                }
                if (!y_bracket_found) {
                    y_table_index = ny-1;
                }
                y_table_index = amrex::min(amrex::max(y_table_index,0), ny-2);

                int row_first_index = (y_table_index  )*nx;
                int row_last_index   = (y_table_index+1)*nx-1;
                bool x_bracket_found = false;
                for (int it = row_first_index; it <= row_last_index && !x_bracket_found; it++) {
                    if (x_dev_ptr[it] > x) {
                        x_table_index = it-row_first_index-1; x_bracket_found = true;
                    }
                }
                if (!x_bracket_found) {
                    x_table_index = nx-1;
                }
                x_table_index = amrex::min(amrex::max(x_table_index,0), nx-2);

                corner_index_11 = y_table_index*nx + x_table_index;
                corner_index_12 = corner_index_11+nx;
                corner_index_21 = corner_index_11+1;
                corner_index_22 = corner_index_12+1;

                x1 = x_dev_ptr[corner_index_11];
                x2 = x_dev_ptr[corner_index_21];
                y1 = y_dev_ptr[y_table_index];
                y2 = y_dev_ptr[y_table_index+1];

                amrex::Real denom = (x2-x1)*(y2-y1);

                if (denom == amrex::Real(0.0)) {
                    z_field_view(i,j,klo) = z_dev_ptr[corner_index_11];
                } else {
                    amrex::Real  weight_11 = (x2-x)*(y2-y)/denom;
                    amrex::Real  weight_12 = (x2-x)*(y-y1)/denom;
                    amrex::Real  weight_21 = (x-x1)*(y2-y)/denom;
                    amrex::Real  weight_22 = (x-x1)*(y-y1)/denom;

                    z_field_view(i,j,klo) = weight_11*z_dev_ptr[corner_index_11] + weight_12*z_dev_ptr[corner_index_12] + weight_21*z_dev_ptr[corner_index_21] + weight_22*z_dev_ptr[corner_index_22];
                }

            } else {

                bool y_bracket_found = false;
                for (int it = 0; it < ny && !y_bracket_found; it++) {
                    if (y_dev_ptr[it] > y) {
                        y_table_index = it-1; y_bracket_found = true;
                    }
                }
                if (!y_bracket_found) {
                    y_table_index = ny-1;
                }
                y_table_index = amrex::max(y_table_index,0);

                bool x_bracket_found = false;
                for (int it = 0; it < nx && !x_bracket_found; it++) {
                    if (x_dev_ptr[it] > x) {
                        x_table_index = it-1; x_bracket_found = true;
                    }
                }
                if (!x_bracket_found) {
                    x_table_index = nx-1;
                }
                x_table_index = amrex::max(x_table_index,0);

                int ip1 = amrex::min(x_table_index+1,nx-1);
                int jp1 = amrex::min(y_table_index+1,ny-1);

                x1 = x_dev_ptr[x_table_index];
                x2 = x_dev_ptr[ip1];
                y1 = y_dev_ptr[y_table_index];
                y2 = y_dev_ptr[jp1];

                corner_index_11 = x_table_index * ny + y_table_index;
                corner_index_21 = ip1            * ny + y_table_index;

                corner_index_12 = x_table_index * ny + jp1;
                corner_index_22 = ip1            * ny + jp1;

                bool interpolate_x = (ip1 != x_table_index) && (x2 != x1);
                bool interpolate_y = (jp1 != y_table_index) && (y2 != y1);

                if (!interpolate_x && !interpolate_y)
                {
                    z_field_view(i,j,klo) = z_dev_ptr[corner_index_11];
                }
                else if (interpolate_x && !interpolate_y)
                {
                    amrex::Real  weight_11 = (x2-x);
                    amrex::Real  weight_21 = (x-x1);
                    amrex::Real denom = (x2-x1);
                    z_field_view(i,j,klo) = (weight_11*z_dev_ptr[corner_index_11] + weight_21*z_dev_ptr[corner_index_21])/denom;
                }
                else if (!interpolate_x && interpolate_y)
                {
                    amrex::Real  weight_11 = (y2-y);
                    amrex::Real  weight_12 = (y-y1);
                    amrex::Real denom = (y2-y1);
                    z_field_view(i,j,klo) = (weight_11*z_dev_ptr[corner_index_11] + weight_12*z_dev_ptr[corner_index_12])/denom;
                }
                else
                {
                    amrex::Real  weight_11 = (x2-x)*(y2-y);
                    amrex::Real  weight_21 = (x-x1)*(y2-y);
                    amrex::Real  weight_12 = (x2-x)*(y-y1);
                    amrex::Real  weight_22 = (x-x1)*(y-y1);
                    amrex::Real denom = (x2-x1)*(y2-y1);
                    z_field_view(i,j,klo) = (weight_11*z_dev_ptr[corner_index_11] + weight_12*z_dev_ptr[corner_index_12] + weight_21*z_dev_ptr[corner_index_21] + weight_22*z_dev_ptr[corner_index_22]) / denom;
                }
            }
        });

        amrex::Gpu::streamSynchronize();
    }

    virtual void
    init_problem_terrain (const amrex::Geometry& geom,
                         amrex::FArrayBox& terrain_height_fab,
                         const double& time)
    {
        std::string terrain_kind = "None";
        amrex::ParmParse problem_parms("prob"); problem_parms.queryAdd("terrain_kind",terrain_kind);

        if (terrain_kind != "None")
        {
            amrex::Print() << "Calling user_spec terrain initialization" << std::endl;
            init_user_terrain(geom,terrain_height_fab,time);

        } else {
            amrex::Print() << "Initializing flat terrain" << std::endl;
            terrain_height_fab.template setVal<amrex::RunOn::Device>(geom.ProbLo(2));

            if (SolverSettings::grid_kind == MeshType::VaryingSpacing) {
                SolverSettings::assign_mesh_type(MeshType::GradedSpacing);
                amrex::Print() << "Resetting mesh type to GradedSpacing" << std::endl;
            }
        }
    }


    virtual void
    atmsim_init_rayleigh_damping (amrex::Vector<amrex::Vector<amrex::Real> >&  ,
                       amrex::Geometry const&  ,
                       std::unique_ptr<amrex::MultiFab>&  ,
                       amrex::Real  )
    {
    }

protected:
    ReferenceValues reference_values;

    void set_reference_values (amrex::Real ref_density, amrex::Real T_0) {
        reference_values.ref_density = ref_density;
        reference_values.T_0 = T_0;
    }

    std::string name () {
        std::string case_tag;
        amrex::ParmParse pp("sim");
        pp.get("case_tag",case_tag); return case_tag;
    }

public:
    void set_physical_z_levels (const amrex::Vector<amrex::Vector<amrex::Real>>& level_heights_stag) {
        physical_z_levels = level_heights_stag;
    }

protected:
    static bool is_stretched_mesh () { return SolverSettings::grid_kind != MeshType::UniformSpacing; }

    [[nodiscard]] amrex::Real physical_z_bottom (const amrex::GeometryData& geomdata, int lev) const {
        return is_stretched_mesh() ? physical_z_levels[lev].front() : geomdata.ProbLo(2);
    }

    [[nodiscard]] amrex::Real physical_z_top (const amrex::GeometryData& geomdata, int lev) const {
        return is_stretched_mesh() ? physical_z_levels[lev].back() : geomdata.ProbHi(2);
    }

    amrex::Vector<amrex::Vector<amrex::Real>> physical_z_levels;
};


extern std::unique_ptr<ProblemSetup> amrex_probinit (const amrex_real* problo,
                                                    const amrex_real* probhi) AMREX_ATTRIBUTE_WEAK;
#endif
