#include <iomanip>
#include <iostream>
#include <string>
#include <ctime>

#include <AMReX_Utility.H>
#include <AMReX_MultiFab.H>

#include "AtmSim_NumConst.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_DatasetPlotFile.H"
#include "AtmSim_NCIface.H"

using namespace amrex;

void
saveNetcdfSnapshot (int lev, int output_file_index, const std::string& dir,
                 const Vector<const MultiFab*> &plotMF,
                 const Vector<std::string> &plot_var_list,
                 const Vector<int>&  ,
                 Array<Real,AMREX_SPACEDIM> prob_lo,
                 Array<Real,AMREX_SPACEDIM> prob_hi,
                 Array<Real,AMREX_SPACEDIM> spacing_in,
                 const Box& subdomain,
                 const double& time,
                 const double& boundary_start_time,
                 const SolverSettings& solveConfig,
                 const Vector<Real>& level_heights_stag,
                 const NCBuildHashes& provenance)
{
    std::string FullPath = dir;
    FullPath += amrex::Concatenate("_d",output_file_index,2) + ".nc";

    Print() << "Writing level " << lev << " ArrayFile plot file " << FullPath << std::endl;

    auto ncf = dataset_utils::DatasetFile::create_parallel(FullPath, NC_HDF5_FORMAT | NC_MPI_FILEIO,
                                           amrex::ParallelContext::CommunicatorSub(), MPI_INFO_NULL);

    auto ba = plotMF[lev]->boxArray();
    auto dm = plotMF[lev]->DistributionMap();

    int nblocks = ba.size();

    int nx = subdomain.length(0);
    int ny = subdomain.length(1);
    int nz = subdomain.length(2);

    int num_pts = nx*ny*nz;

    int n_data_items = plotMF[lev]->nComp();

    ncf.enter_define_mode();

    const std::string time_dim_name   = "num_time_steps";
    const std::string block_dim_name   = "num_blocks";
    const std::string point_dim_name   = "num_pts";
    const std::string x_dim_name   = "nx";
    const std::string y_dim_name   = "ny";
    const std::string z_dim_name   = "nz";

    const std::string geo_dim_name = "num_geo_dims";

    ncf.put_attribute("title", "ATMSIM ArrayFile Plot data output");

    if (!provenance.atmsim_git_hash.empty()) {
        ncf.put_attribute("atmsim_git_hash", provenance.atmsim_git_hash);
    }
    if (!provenance.framework_git_hash.empty()) {
        ncf.put_attribute("framework_git_hash", provenance.framework_git_hash);
    }
    if (!provenance.land_model_git_hash.empty()) {
        ncf.put_attribute("land_model_git_hash", provenance.land_model_git_hash);
    }

    ncf.declare_dim(geo_dim_name, AMREX_SPACEDIM);
    ncf.declare_dim(point_dim_name  , num_pts);
    ncf.declare_dim(block_dim_name  , nblocks);

    ncf.declare_dim(time_dim_name, NC_GROWABLE_DIM);
    ncf.declare_dim(x_dim_name, nx);
    ncf.declare_dim(y_dim_name, ny);
    ncf.declare_dim(z_dim_name, nz);

    ncf.declare_variable("probLo"  ,   DATASET_FLOAT,  {geo_dim_name});
    ncf.declare_variable("probHi"  ,   DATASET_FLOAT,  {geo_dim_name});

    ncf.declare_variable("Geom.smallend", DATASET_INT, {geo_dim_name});
    ncf.declare_variable("Geom.bigend"  , DATASET_INT, {geo_dim_name});
    ncf.declare_variable("CellSize"     , DATASET_FLOAT, {geo_dim_name});

    ncf.declare_variable("x_coords", DATASET_DOUBLE, {point_dim_name});
    ncf.declare_variable("y_coords", DATASET_DOUBLE, {point_dim_name});
    ncf.declare_variable("z_grid_pts", DATASET_DOUBLE, {point_dim_name});

    for (int i = 0; i < plot_var_list.size(); i++) {
        ncf.declare_variable(plot_var_list[i], DATASET_DOUBLE, {z_dim_name, y_dim_name, x_dim_name});
    }

    ncf.exit_define_mode();

    if (n_data_items == 0) {
      amrex::Error("Must specify at least one valid data item to plot");
    }

    ncf.put_attribute("number_variables", std::vector<int>{n_data_items});
    ncf.put_attribute("space_dimension", std::vector<int>{AMREX_SPACEDIM});
    ncf.put_attribute("current_time", std::vector<double>{time});
    ncf.put_attribute("start_time", std::vector<double>{boundary_start_time});
    ncf.put_attribute("CurrentLevel", std::vector<int>{lev});

    Real dx[AMREX_SPACEDIM];
    for (int i = 0; i < AMREX_SPACEDIM; i++) {
       dx[i] = spacing_in[i];
    }

    amrex::Vector<Real> probLo;
    amrex::Vector<Real> probHi;
    for (int i = 0; i < AMREX_SPACEDIM; i++) {
      probLo.push_back(prob_lo[i]);
      probHi.push_back(prob_hi[i]);
    }

    auto physical_lo_var = ncf.var("probLo");
    physical_lo_var.parallel_access(NC_JOINT_ACCESS);
    physical_lo_var.put(probLo.data(), {0}, {AMREX_SPACEDIM});

    auto physical_hi_var = ncf.var("probHi");
    physical_hi_var.parallel_access(NC_JOINT_ACCESS);
    physical_hi_var.put(probHi.data(), {0}, {AMREX_SPACEDIM});

    amrex::Vector<int> smallend;
    amrex::Vector<int> bigend;
    smallend.clear(); bigend.clear();
    for (int j = 0; j < AMREX_SPACEDIM; j++) {
       smallend.push_back(subdomain.smallEnd(j));
         bigend.push_back(subdomain.bigEnd(j));
    }

    auto domain_index_lo_var = ncf.var("Geom.smallend");
    domain_index_lo_var.parallel_access(NC_JOINT_ACCESS);
    domain_index_lo_var.put(smallend.data(), {0}, {AMREX_SPACEDIM});

    auto domain_index_hi_var = ncf.var("Geom.bigend");
    domain_index_hi_var.parallel_access(NC_JOINT_ACCESS);
    domain_index_hi_var.put(bigend.data(), {0}, {AMREX_SPACEDIM});

    amrex::Vector<Real> CellSize;
    CellSize.clear();
    for (Real& j : dx) {
        CellSize.push_back(j);
    }
    auto cell_size_var = ncf.var("CellSize");
    cell_size_var.parallel_access(NC_JOINT_ACCESS);
    cell_size_var.put(CellSize.data(), {0}, {AMREX_SPACEDIM});

    ncf.put_attribute("DefaultGeometry", std::vector<int>{amrex::DefaultGeometry().Coord()});

    std::vector<Real> x_coords;
    std::vector<Real> y_coords;
    std::vector<Real> z_grid_pts;
    long unsigned point_write_offset = 0;
    long unsigned point_write_count    = 0;

    if (solveConfig.grid_kind == MeshType::UniformSpacing) {
        for (int i = 0; i < ba.size(); ++i) {
            auto bx = ba[i];
            if (subdomain.contains(bx)) {
                const auto region_lo = bx.smallEnd();
                x_coords.clear(); y_coords.clear(); z_grid_pts.clear();
                for (auto k3 = 0; k3 < bx.length(2); ++k3) {
                    for (auto k2 = 0; k2 < bx.length(1); ++k2) {
                        for (auto k1 = 0; k1 < bx.length(0); ++k1) {
                            x_coords.push_back(prob_lo[0]+dx[0]*(static_cast<Real>(region_lo[0]+k1)+half_value));
                            y_coords.push_back(prob_lo[1]+dx[1]*(static_cast<Real>(region_lo[1]+k2)+half_value));
                            z_grid_pts.push_back(prob_lo[2]+dx[2]*(static_cast<Real>(region_lo[2]+k3)+half_value));
                         }
                    }
                }

                point_write_offset += point_write_count;
                point_write_count = bx.numPts();

                auto x_coord_var = ncf.var("x_coords");
                auto y_coord_var = ncf.var("y_coords");
                auto z_coord_var = ncf.var("z_grid_pts");

                x_coord_var.parallel_access(NC_JOINT_ACCESS);
                y_coord_var.parallel_access(NC_JOINT_ACCESS);
                z_coord_var.parallel_access(NC_JOINT_ACCESS);

                x_coord_var.put(x_coords.data(), {point_write_offset}, {point_write_count});
                y_coord_var.put(y_coords.data(), {point_write_offset}, {point_write_count});
                z_coord_var.put(z_grid_pts.data(), {point_write_offset}, {point_write_count});
           }
       }
   }
   else if (solveConfig.grid_kind == MeshType::GradedSpacing)
   {
        for (int i = 0; i < ba.size(); ++i) {
            auto bx = ba[i];
            if (subdomain.contains(bx)) {
                const auto region_lo = bx.smallEnd();
                x_coords.clear(); y_coords.clear(); z_grid_pts.clear();
                for (auto k3 = 0; k3 < bx.length(2); ++k3) {
                    for (auto k2 = 0; k2 < bx.length(1); ++k2) {
                        for (auto k1 = 0; k1 < bx.length(0); ++k1) {
                            x_coords.push_back(prob_lo[0]+dx[0]*(static_cast<Real>(region_lo[0]+k1)+half_value));
                            y_coords.push_back(prob_lo[1]+dx[1]*(static_cast<Real>(region_lo[1]+k2)+half_value));
                            z_grid_pts.push_back(half_value * (level_heights_stag[region_lo[2]+k3] + level_heights_stag[region_lo[2]+k3+1]));
                         }
                    }
                }

                point_write_offset += point_write_count;
                point_write_count = bx.numPts();

                auto x_coord_var = ncf.var("x_coords");
                auto y_coord_var = ncf.var("y_coords");
                auto z_coord_var = ncf.var("z_grid_pts");

                x_coord_var.parallel_access(NC_JOINT_ACCESS);
                y_coord_var.parallel_access(NC_JOINT_ACCESS);
                z_coord_var.parallel_access(NC_JOINT_ACCESS);

                x_coord_var.put(x_coords.data(), {point_write_offset}, {point_write_count});
                y_coord_var.put(y_coords.data(), {point_write_offset}, {point_write_count});
                z_coord_var.put(z_grid_pts.data(), {point_write_offset}, {point_write_count});
           }
       }
   }

   const int ncomp = plotMF[lev]->nComp();

   for (int k(0); k < ncomp; ++k) {
       ncf.var(plot_var_list[k]).parallel_access(NC_SOLO_ACCESS);
   }

   for (MFIter mfi(*plotMF[lev]); mfi.isValid(); ++mfi)
   {
       auto bx = mfi.validbox();

       if (subdomain.contains(bx))

       {
           long unsigned box_size_x = bx.length()[0];
           long unsigned box_size_y = bx.length()[1];
           long unsigned box_size_z = bx.length()[2];

           long unsigned box_start_x  = static_cast<long unsigned>(bx.smallEnd()[0]-subdomain.smallEnd()[0]);
           long unsigned box_start_y  = static_cast<long unsigned>(bx.smallEnd()[1]-subdomain.smallEnd()[1]);
           long unsigned box_start_z  = static_cast<long unsigned>(bx.smallEnd()[2]-subdomain.smallEnd()[2]);

           for (int k(0); k < ncomp; ++k) {
               FArrayBox tmp;
               tmp.resize(bx, 1, amrex::The_Pinned_Arena());
               tmp.template copy<RunOn::Device>((*plotMF[lev])[mfi.index()], k, 0, 1);
               Gpu::streamSynchronize();

               auto plot_field_var = ncf.var(plot_var_list[k]);
               plot_field_var.put(tmp.dataPtr(), {box_start_z,box_start_y,box_start_x},
                                              {box_size_z, box_size_y, box_size_x});
           }
       }
   }
   ncf.close();
}
