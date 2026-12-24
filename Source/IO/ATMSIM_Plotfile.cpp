#include "ATMSIM.H"
#include "AtmSim_Constants.H"
#include "AtmSim_EpochTime.H"
#include "ATMSIM_DatasetPlotFile.H"
#include "AtmSim_LsmSourceGitHash.H"
#include "AtmSim_OutputSelect.H"
#include "ATMSIM_SourceTermHeaders.H"
#include "ATMSIM_RadarReflectivity.H"
#include "ATMSIM_TerrainGeometry.H"
#include "ATMSIM_Utils.H"
#include <AMReX_buildInfo.H>

#include <bit>
#include <cstdint>
#include <fstream>
#include <iomanip>

using namespace amrex;

namespace {
void
EmitNodalVtkLevels (const std::string& dir, const std::string& vtm_file_stem, const std::string& varname,
               const Vector<const MultiFab*>& mf, const Vector<Geometry>& geom)
{
    UtilCreateDirectoryDestructive(dir, true);
    const std::string parent   = dir.substr(0, dir.find_last_of('/') + 1);
    const std::string dir_leaf = dir.substr(parent.size());

    const char* byte_order = "LittleEndian";
    if constexpr (std::endian::native == std::endian::big) { byte_order = "BigEndian"; }

    auto vti_piece_name = [] (int lev, int box) {
        return "L" + std::to_string(lev) + "_B" + std::to_string(box) + ".vti";
    };
    auto extent = [] (const Box& bx) {
        const IntVect lo = bx.smallEnd(), hi = bx.bigEnd();
        return std::to_string(lo[0]) + " " + std::to_string(hi[0]) + " " +
               std::to_string(lo[1]) + " " + std::to_string(hi[1]) + " " +
               std::to_string(lo[2]) + " " + std::to_string(hi[2]);
    };

    for (int lev = 0; lev < mf.size(); ++lev) {
        const Real* plo = geom[lev].ProbLo();
        const Real* dx  = geom[lev].CellSize();

        Vector<int> box_index;
        Vector<std::unique_ptr<FArrayBox>> host_fab_copies;
        for (MFIter mfi(*mf[lev]); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            host_fab_copies.push_back(std::make_unique<FArrayBox>(bx, 1, The_Pinned_Arena()));
            host_fab_copies.back()->copy<RunOn::Device>((*mf[lev])[mfi], bx);
            box_index.push_back(mfi.index());
        }
        Gpu::streamSynchronize();

        for (int n = 0; n < host_fab_copies.size(); ++n) {
            const FArrayBox& hfab = *host_fab_copies[n];
            const Box& bx = hfab.box();
            const auto npts = static_cast<std::size_t>(bx.numPts());
            std::vector<float> data(npts);
            const Real* src = hfab.dataPtr();
            for (std::size_t m = 0; m < npts; ++m) { data[m] = static_cast<float>(src[m]); }
            const auto nbytes = static_cast<std::uint64_t>(npts * sizeof(float));

            const std::string fname = dir + "/" + vti_piece_name(lev, box_index[n]);
            std::ofstream ofs(fname, std::ios::binary);
            if (!ofs.is_open()) { FileOpenFailed(fname); }
            ofs << std::setprecision(17)
                << "<?xml version=\"1.0\"?>\n"
                << "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"" << byte_order
                << "\" header_type=\"UInt64\">\n"
                << "<ImageData WholeExtent=\"" << extent(bx) << "\" Origin=\""
                << plo[0] << " " << plo[1] << " " << plo[2] << "\" Spacing=\""
                << dx[0] << " " << dx[1] << " " << dx[2] << "\">\n"
                << "<Piece Extent=\"" << extent(bx) << "\">\n"
                << "<PointData Scalars=\"" << varname << "\">\n"
                << "<DataArray type=\"Float32\" Name=\"" << varname
                << "\" format=\"appended\" offset=\"0\"/>\n"
                << "</PointData>\n<CellData/>\n</Piece>\n</ImageData>\n"
                << "<AppendedData encoding=\"raw\">\n_";
            ofs.write(reinterpret_cast<const char*>(&nbytes), sizeof(nbytes));
            ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(nbytes));
            ofs << "\n</AppendedData>\n</VTKFile>\n";
            ofs.close();
            if (ofs.fail()) { Abort("EmitNodalVtkLevels: failed writing " + fname); }
        }
    }

    if (ParallelDescriptor::IOProcessor()) {
        const std::string fname = parent + vtm_file_stem + ".vtm";
        std::ofstream ofs(fname);
        if (!ofs.is_open()) { FileOpenFailed(fname); }
        ofs << "<?xml version=\"1.0\"?>\n"
            << "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" byte_order=\"" << byte_order << "\">\n"
            << "<vtkMultiBlockDataSet>\n";
        for (int lev = 0; lev < mf.size(); ++lev) {
            ofs << "<Block index=\"" << lev << "\" name=\"Level_" << lev << "\">\n";
            for (int b = 0; b < mf[lev]->boxArray().size(); ++b) {
                ofs << "<DataSet index=\"" << b << "\" file=\"" << dir_leaf << "/" << vti_piece_name(lev, b) << "\"/>\n";
            }
            ofs << "</Block>\n";
        }
        ofs << "</vtkMultiBlockDataSet>\n</VTKFile>\n";
        ofs.close();
        if (ofs.fail()) { Abort("EmitNodalVtkLevels: failed writing " + fname); }
    }
}
}

void
ATMSIM::SaveEBLevelSet ()
{
    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
        Print() << "WARNING: EB level set output assumes uniform dz (grid_kind = UniformSpacing); "
                << "skipping it" << std::endl;
        return;
    }
    Vector<const MultiFab*> ls(finest_level+1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        ls[lev] = &EBFactory(lev).getLevelSet();
    }
    const std::string output_dir_path = snap3d_prefix_1.substr(0, snap3d_prefix_1.find_last_of('/') + 1);
    EmitNodalVtkLevels(output_dir_path + "eb_levelset", "eb_levelset", "levelset", ls, geom);
}


void
ATMSIM::setPlotVariables (const std::string& plot_var_str, Vector<std::string>& plot_var_list)
{
    ParmParse pp(input_namespace);

    if (pp.contains(plot_var_str.c_str()))
    {
        std::string nm;

        int nPltVars = pp.countval(plot_var_str.c_str());

        for (int i = 0; i < nPltVars; i++)
        {
            pp.get(plot_var_str.c_str(), nm, i);

            if (!containerIncludes(plot_var_list, nm)) {
                plot_var_list.push_back(nm);
            }
        }
    } else {
        plot_var_list.clear();
    }

    normalizePlot3DNames(plot_var_list);
}

void
ATMSIM::normalizePlot3DNames (Vector<std::string>& plot_var_list)
{
    Vector<std::string> accepted_plot_names;
    atmsim_plotfile::Plot3DFieldAvailability capabilities;
    atmsim_plotfile::plot3d_fill_state_caps(capabilities,
                                                solveConfig.humid_indices,
                                                micro->Get_Field_Moist_Size(),
                                                micro->Get_Total_Comp_Count());
    capabilities.time_average_enabled = solveConfig.time_avg_velocity;
    capabilities.interval_avg_enabled = solveConfig.accumulate_mean_vars;
    capabilities.radiation_heating_enabled =
        atmsim_plotfile::radiation_heating_possible(solveConfig.radiation_type);
    capabilities.eddy_diffusivity_enabled = true;
    capabilities.dissipation_enabled = true;
    capabilities.wall_distance_enabled = true;
    for (int lev = 0; lev <= max_level; ++lev) {
        capabilities.eddy_diffusivity_enabled =
            capabilities.eddy_diffusivity_enabled && solveConfig.turbSettings[lev].use_eddy_diffusivity;
        capabilities.dissipation_enabled =
            capabilities.dissipation_enabled &&
            (solveConfig.diffusionSettings.transport_coeff_mode != TransportCoeffMode::None ||
             solveConfig.turbSettings[lev].use_eddy_diffusivity);
        capabilities.wall_distance_enabled =
            capabilities.wall_distance_enabled &&
            solveConfig.turbSettings[lev].rans_model != ClosureType::None;
    }

    for (int i = 0; i < state_var_names.size(); ++i) {
        if (containerIncludes(plot_var_list, state_var_names[i])) {
            if (atmsim_plotfile::plot3d_fixed_var_usable(state_var_names[i], capabilities)) {
                accepted_plot_names.push_back(state_var_names[i]);
            }
        }
    }

    if (containerIncludes(plot_var_list, "x_velocity") ||
        containerIncludes(plot_var_list, "y_velocity") ||
        containerIncludes(plot_var_list, "z_velocity")) {
        accepted_plot_names.push_back("x_velocity");
        accepted_plot_names.push_back("y_velocity");
        accepted_plot_names.push_back("z_velocity");
    }

    const bool windfarm_is_actdisk  = (solveConfig.turbine_array_type == WindParkKind::UniformDisk ||
                            solveConfig.turbine_array_type == WindParkKind::BladeElemDisk);
    const bool windfarm_active = (solveConfig.turbine_array_type == WindParkKind::DiskAreaTke ||
                            solveConfig.turbine_array_type == WindParkKind::EWP   || windfarm_is_actdisk);

    for (int i = 0; i < computed_field_names.size(); ++i) {
        if ( containerIncludes(plot_var_list, computed_field_names[i]) ) {
            bool keep_derived = ( (solveConfig.terrain_mode == TerrainKind::BodyForcing || solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing ) ||
                               (computed_field_names[i] != "terrain_IB_mask") );
            keep_derived     &= ( ibebal_params.enable ||
                               (computed_field_names[i] != "ibebal_nfaces" && computed_field_names[i] != "ibebal_tskin" &&
                                computed_field_names[i] != "ibseb_sw_abs" && computed_field_names[i] != "ibseb_shadow" &&
                                computed_field_names[i] != "ibseb_lw_net" && computed_field_names[i] != "ibseb_f_sky" &&
                                computed_field_names[i] != "ibebal_H" && computed_field_names[i] != "ibseb_G") );
            keep_derived     &= ( (SolverSettings::terrain_mode == TerrainKind::StaticConforming) ||
                               (SolverSettings::terrain_mode == TerrainKind::DeformingMesh) ||
                               (computed_field_names[i] != "detJ") );
            keep_derived     &= ( (SolverSettings::terrain_mode == TerrainKind::StaticConforming) ||
                               (SolverSettings::terrain_mode == TerrainKind::DeformingMesh) ||
                               (computed_field_names[i] != "z_phys_mf") );
            keep_derived     &= ( (SolverSettings::terrain_mode == TerrainKind::StaticConforming) ||
                               (SolverSettings::terrain_mode == TerrainKind::DeformingMesh) ||
                               (computed_field_names[i] != "h_xi" && computed_field_names[i] != "h_eta" &&
                                computed_field_names[i] != "h_zeta") );
            keep_derived     &= ( windfarm_active ||
                               (computed_field_names[i] != "turb_total" && computed_field_names[i] != "SMark0") );
            keep_derived     &= ( windfarm_is_actdisk  || (computed_field_names[i] != "SMark1") );
            if (keep_derived)
            {
                if (atmsim_plotfile::plot3d_fixed_var_usable(computed_field_names[i], capabilities)) {
                    accepted_plot_names.push_back(computed_field_names[i]);
                }
            }
        }
    }

    Vector<std::string> unallocated_particle_field_names;
    for (const auto& name : particleStore.pendingNames()) {
        unallocated_particle_field_names.push_back(name);
    }
    for (const auto& name : particleStore.activeNames()) {
        if (!containerIncludes(unallocated_particle_field_names, name)) {
            unallocated_particle_field_names.push_back(name);
        }
    }
    for (const auto& name : atmsim_plotfile::plot3d_chosen_count_labels(
             plot_var_list, unallocated_particle_field_names)) {
        accepted_plot_names.push_back(name + "_count");
    }

    plot_var_list = accepted_plot_names;
}

void
ATMSIM::addPlotVariables (const std::string& plot_var_str, Vector<std::string>& a_plot_var_list)
{
    ParmParse pp(input_namespace);

    Vector<std::string> plot_var_list(0);
    if (pp.contains(plot_var_str.c_str())) {
        std::string nm;
        int nPltVars = pp.countval(plot_var_str.c_str());
        for (int i = 0; i < nPltVars; i++) {
            pp.get(plot_var_str.c_str(), nm, i);
            if (!containerIncludes(plot_var_list, nm)) {
                plot_var_list.push_back(nm);
            }
        }
    }

    addPlot3DVariables(plot_var_list, a_plot_var_list);

    for (const auto& plot_label : plot_var_list) {
        if (!containerIncludes(a_plot_var_list, plot_label)) {
             if (amrex::ParallelDescriptor::IOProcessor()) {
                 Warning("\nWARNING: Requested to plot variable '" + plot_label + "' but it is not available");
             }
        }
    }
}

void
ATMSIM::addPlot3DVariables (const Vector<std::string>& plot_var_list,
                            Vector<std::string>& a_plot_var_list)
{
    Vector<std::string> accepted_plot_names(0);
    Vector<std::string> particle_grid_labels;
    particleStore.FetchMeshPlotVarNames( particle_grid_labels );
    if (particle_grid_labels.size() > 0) {
        static bool print_header_pending = true;
        if (print_header_pending) {
            Print() << "ParticleRegistry: the following additional GridBased variables are available to plot:\n";
            for (int i = 0; i < particle_grid_labels.size(); i++) {
                Print() << "    " << particle_grid_labels[i] << "\n";
            }
            print_header_pending = false;
        }
        for (int i = 0; i < particle_grid_labels.size(); i++) {
            std::string tmp(particle_grid_labels[i]);
            if (containerIncludes(plot_var_list, tmp) &&
                !containerIncludes(accepted_plot_names, tmp)) {
                accepted_plot_names.push_back(tmp);
            }
        }
    }

    {
        Vector<std::string> micro_plot_labels;
        micro->ListPlotVarNames(micro_plot_labels);
        if (micro_plot_labels.size() > 0) {
            static bool print_header_pending = true;
            if (print_header_pending) {
                Print() << getEnumNameString(solveConfig.moist_physics_kind)
                        << ": the following additional variables are available to plot:\n";
                for (int i = 0; i < micro_plot_labels.size(); i++) {
                    Print() << "    " << micro_plot_labels[i] << "\n";
                }
                print_header_pending = false;
            }
            for (auto& plot_label : micro_plot_labels) {
                if (containerIncludes(plot_var_list, plot_label) &&
                    !containerIncludes(accepted_plot_names, plot_label)) {
                    accepted_plot_names.push_back(plot_label);
                }
            }
        }
    }




    for (int i = 0; i < accepted_plot_names.size(); i++) {
        if (!containerIncludes(a_plot_var_list, accepted_plot_names[i])) {
            a_plot_var_list.push_back(accepted_plot_names[i]);
        }
    }
}

Vector<std::string>
ATMSIM::PlotFileVarNames (Vector<std::string> plot_var_list )
{
    Vector<std::string> names;

    names.insert(names.end(), plot_var_list.begin(), plot_var_list.end());

    return names;

}

void
ATMSIM::PreparePlot3DWorkspace (const Vector<std::string>& plot_var_list, Field3DWorkspace& scratch,
                         int max_lev, bool sync_sol_flag)
{
    auto& mf_cc_velocity = scratch.mf_cc_velocity;
    auto& mf_cc_stress = scratch.mf_cc_stress;
    auto& mf_cc_forcing  = scratch.mf_cc_forcing;

    mf_cc_velocity.resize(finest_level+1);
    mf_cc_stress.resize(finest_level+1);
    mf_cc_forcing.resize(finest_level+1);

    const int max_plot_lev = (max_lev < 0) ? finest_level : std::min(max_lev, finest_level);

    if (sync_sol_flag
        && Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian
        && solveConfig.coupling_mode == FeedbackMode::Feedback
        && finest_level >= 1) {
        micro->CoarsenMicroFields(finest_level);
        for (int flev = finest_level-1; flev >= 0; --flev) {
            CoarsenMoistState(flev);
        }
    }


    PopulateCoarseLevelPatch(0, t_new[0], {&vars_next[0][Vars::cons], &vars_next[0][Vars::xvel],
                       &vars_next[0][Vars::yvel], &vars_next[0][Vars::zvel]});

    for (int lev = 1; lev <= max_plot_lev; ++lev) {
        bool fill_set_enabled = false;
        PopulateFineLevelPatch(lev, t_new[lev], {&vars_next[lev][Vars::cons], &vars_next[lev][Vars::xvel],
                           &vars_next[lev][Vars::yvel], &vars_next[lev][Vars::zvel]},
                          {&vars_next[lev][Vars::cons], &mom_x_new[lev], &mom_y_new[lev], &mom_z_new[lev]},
                           fill_set_enabled);
    }

    for (int lev = 0; lev <= finest_level; ++lev) {
        for (int model_var(0); model_var<moist_mf_list[lev].size(); ++model_var) {
            moist_mf_list[lev][model_var] = micro->Get_MoistField_Ptr(lev,model_var);
        }
    }


    if (containerIncludes(plot_var_list, "x_velocity"    ) ||
        containerIncludes(plot_var_list, "y_velocity"    ) ||
        containerIncludes(plot_var_list, "z_velocity"    ) ||
        containerIncludes(plot_var_list, "magvel"        ) ||
        containerIncludes(plot_var_list, "helicity"      ) ||
        containerIncludes(plot_var_list, "local_helicity") ||
        containerIncludes(plot_var_list, "vort_stretching") ||
        containerIncludes(plot_var_list, "lateral_convergence") ||
        containerIncludes(plot_var_list, "vorticity_x"   ) ||
        containerIncludes(plot_var_list, "vorticity_y"   ) ||
        containerIncludes(plot_var_list, "vorticity_z"   ) ) {

        for (int lev = 0; lev <= max_plot_lev; ++lev) {
            mf_cc_velocity[lev].define(grids[lev], dmap[lev], AMREX_SPACEDIM, IntVect(1,1,1));
            mf_cc_velocity[lev].setVal(sentinel_large_value);
            average_face_to_cellcenter(mf_cc_velocity[lev],0,
                                       Array<const MultiFab*,3>{&vars_next[lev][Vars::xvel],
                                                                &vars_next[lev][Vars::yvel],
                                                                &vars_next[lev][Vars::zvel]}, 1);
        }
    }


    if (containerIncludes(plot_var_list, "Tau11" ) ||
        containerIncludes(plot_var_list, "Tau12" ) ||
        containerIncludes(plot_var_list, "StressXZ" ) ||
        containerIncludes(plot_var_list, "Tau21" ) ||
        containerIncludes(plot_var_list, "Tau22" ) ||
        containerIncludes(plot_var_list, "StressYZ" ) ||
        containerIncludes(plot_var_list, "Tau31" ) ||
        containerIncludes(plot_var_list, "Tau32" ) ||
        containerIncludes(plot_var_list, "Tau33" )) {

        for (int lev = 0; lev <= max_plot_lev; ++lev) {
            mf_cc_stress[lev].define(grids[lev], dmap[lev], 9, IntVect(1,1,1));
            mf_cc_stress[lev].setVal(sentinel_large_value);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_cc_stress[lev],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx_zone= mfi.tilebox();

                const Array4<Real>  shear_stress_12 = (Tau[lev][StressIndex::shear_stress_12]) ? Tau[lev][StressIndex::shear_stress_12]->array(mfi) : Array4<Real>{};
                const Array4<Real>  stress_yx = (Tau[lev][StressIndex::stress_yx]) ? Tau[lev][StressIndex::stress_yx]->array(mfi) : shear_stress_12;

                const Array4<Real>  stress13_mf = (Tau[lev][StressIndex::stress13_mf]) ? Tau[lev][StressIndex::stress13_mf]->array(mfi) : Array4<Real>{};
                const Array4<Real>  stress_zx = (Tau[lev][StressIndex::stress_zx]) ? Tau[lev][StressIndex::stress_zx]->array(mfi) : stress13_mf;

                const Array4<Real>  stress23_mf = (Tau[lev][StressIndex::stress23_mf]) ? Tau[lev][StressIndex::stress23_mf]->array(mfi) : Array4<Real>{};
                const Array4<Real>  stress_zy = (Tau[lev][StressIndex::stress_zy]) ? Tau[lev][StressIndex::stress_zy]->array(mfi) : stress23_mf;

                const Array4<Real>& stress_cc_arr   = mf_cc_stress[lev].array(mfi);
                ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    stress_cc_arr(i, j, k, StressIndex::shear_stress_12) = (shear_stress_12) ? fourth * (shear_stress_12(i, j, k) + shear_stress_12(i, j+1, k) + shear_stress_12(i+1,j+1,k) + shear_stress_12(i+1, j, k)) : zero;
                    stress_cc_arr(i, j, k, StressIndex::stress_yx) = (stress_yx) ? fourth * (stress_yx(i, j, k) + stress_yx(i, j+1, k) + stress_yx(i+1,j+1,k) + stress_yx(i+1, j, k)) : zero;
                    stress_cc_arr(i, j, k, StressIndex::stress13_mf) = (stress13_mf) ? fourth * (stress13_mf(i, j, k) + stress13_mf(i, j, k+1) + stress13_mf(i+1,j,k+1) + stress13_mf(i+1, j, k)) : zero;
                    stress_cc_arr(i, j, k, StressIndex::stress_zx) = (stress_zx) ? fourth * (stress_zx(i, j, k) + stress_zx(i, j, k+1) + stress_zx(i+1,j,k+1) + stress_zx(i+1, j, k)) : zero;
                    stress_cc_arr(i, j, k, StressIndex::stress23_mf) = (stress23_mf) ? fourth * (stress23_mf(i, j, k) + stress23_mf(i, j, k+1) + stress23_mf(i,j+1,k+1) + stress23_mf(i, j+1, k)) : zero;
                    stress_cc_arr(i, j, k, StressIndex::stress_zy) = (stress_zy) ? fourth * (stress_zy(i, j, k) + stress_zy(i, j, k+1) + stress_zy(i,j+1,k+1) + stress_zy(i, j+1, k)) : zero;
                });
            }
        }
    }

    if (containerIncludes(plot_var_list, "sfs_heat_flux1" ) ||
        containerIncludes(plot_var_list, "sfs_heat_flux2" ) ||
        containerIncludes(plot_var_list, "heat_flux_zface" ) ||
        containerIncludes(plot_var_list, "sfs_scalar1_flux1" ) ||
        containerIncludes(plot_var_list, "sfs_scalar1_flux2" ) ||
        containerIncludes(plot_var_list, "sfs_scalar1_flux3" ) ||
        containerIncludes(plot_var_list, "sfs_scalar2_flux3" ))
    {
        for (int lev = 0; lev <= max_plot_lev; ++lev) {
            mf_cc_forcing[lev].define(grids[lev], dmap[lev], 7, IntVect(1,1,1));
            mf_cc_forcing[lev].setVal(sentinel_large_value);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_cc_forcing[lev],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx_zone= mfi.tilebox();

                const Array4<Real>& sfs_heat_flux1 = (subfilter_hfx1_lev[lev]) ? subfilter_hfx1_lev[lev]->array(mfi) : Array4<Real>{};
                const Array4<Real>& sfs_heat_flux2 = (subfilter_hfx2_lev[lev]) ? subfilter_hfx2_lev[lev]->array(mfi) : Array4<Real>{};
                const Array4<Real>& heat_flux_zface = (subfilter_hfx3_lev[lev]) ? subfilter_hfx3_lev[lev]->array(mfi) : Array4<Real>{};
                const Array4<Real>& sfs_scalar1_flux1 = (subfilter_q1fx1_lev[lev]) ? subfilter_q1fx1_lev[lev]->array(mfi) : Array4<Real>{};
                const Array4<Real>& sfs_scalar1_flux2 = (subfilter_q1fx2_lev[lev]) ? subfilter_q1fx2_lev[lev]->array(mfi) : Array4<Real>{};
                const Array4<Real>& sfs_scalar1_flux3 = (subfilter_q1fx3_lev[lev]) ? subfilter_q1fx3_lev[lev]->array(mfi) : Array4<Real>{};
                const Array4<Real>& sfs_scalar2_flux3 = (subfilter_q2fx3_lev[lev]) ? subfilter_q2fx3_lev[lev]->array(mfi) : Array4<Real>{};

                const Array4<Real>& stress_fx_arr   = mf_cc_forcing[lev].array(mfi);
                ParallelFor(bx_zone, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    stress_fx_arr(i, j, k, 0) = (sfs_heat_flux1) ? 0.5 * (sfs_heat_flux1(i, j, k) + sfs_heat_flux1(i+1, j  , k)) : 0.0;
                    stress_fx_arr(i, j, k, 1) = (sfs_heat_flux2) ? 0.5 * (sfs_heat_flux2(i, j, k) + sfs_heat_flux2(i  , j+1, k)) : 0.0;
                    stress_fx_arr(i, j, k, 2) = (heat_flux_zface) ? 0.5 * (heat_flux_zface(i, j, k) + heat_flux_zface(i  , j  , k+1)) : 0.0;
                    stress_fx_arr(i, j, k, 3) = (sfs_scalar1_flux1) ? 0.5 * (sfs_scalar1_flux1(i, j, k) + sfs_scalar1_flux1(i+1, j  , k)) : 0.0;
                    stress_fx_arr(i, j, k, 4) = (sfs_scalar1_flux2) ? 0.5 * (sfs_scalar1_flux2(i, j, k) + sfs_scalar1_flux2(i  , j+1, k)) : 0.0;
                    stress_fx_arr(i, j, k, 5) = (sfs_scalar1_flux3) ? 0.5 * (sfs_scalar1_flux3(i, j, k) + sfs_scalar1_flux3(i  , j  , k+1)) : 0.0;
                    stress_fx_arr(i, j, k, 6) = (sfs_scalar2_flux3) ? 0.5 * (sfs_scalar2_flux3(i, j, k) + sfs_scalar2_flux3(i  , j  , k+1)) : 0.0;
                });
            }
        }
    }

    if ( containerIncludes(plot_var_list, "vorticity_x")||
         containerIncludes(plot_var_list, "vorticity_y") ||
         containerIncludes(plot_var_list, "vorticity_z") ||
         containerIncludes(plot_var_list, "helicity") ||
         containerIncludes(plot_var_list, "local_helicity") ||
         containerIncludes(plot_var_list, "vort_stretching") ||
         containerIncludes(plot_var_list, "lateral_convergence") )
    {
        amrex::Interpolater* mapper = &cell_cons_interp;
        PopulateBoundaryCellVels(mf_cc_velocity[0],geom[0]);
        for (int lev = 1; lev <= max_plot_lev; ++lev)
        {
            Real new_time = static_cast<Real>(t_new[lev]);
            Vector<MultiFab*> fmf = {&(mf_cc_velocity[lev]), &(mf_cc_velocity[lev])};
            Vector<Real> ftime    = {new_time,new_time};
            Vector<MultiFab*> cmf = {&mf_cc_velocity[lev-1], &mf_cc_velocity[lev-1]};
            Vector<Real> ctime    = {new_time,new_time};

            FillPatchTwoLevels(mf_cc_velocity[lev], mf_cc_velocity[lev].nGrowVect(), IntVect(0,0,0),
                               static_cast<Real>(t_new[lev]), cmf, ctime, fmf, ftime,
                               0, 0, mf_cc_velocity[lev].nComp(), geom[lev-1], geom[lev],
                               refRatio(lev-1), mapper, domain_bc_records,
                               ReferenceBoundaryIds::ref_density_bc_comp);
            PopulateBoundaryCellVels(mf_cc_velocity[lev],geom[lev]);
        }
    }
}

void
ATMSIM::PopulatePlot3DVars (int lev,
                     const Vector<std::string>& plot_var_list,
                     Field3DWorkspace& scratch,
                     MultiFab& mf_plot_target,
                     int dst_comp_count,
                     Real tnew)
{
    auto& mf_cc_velocity = scratch.mf_cc_velocity;
    auto& mf_cc_stress = scratch.mf_cc_stress;
    auto& mf_cc_forcing  = scratch.mf_cc_forcing;

    if (nan_scan_enabled) {
        scan_negative_theta(vars_next[lev][Vars::cons]);
    }

    int plot_comp_cursor = 0;
    const int level_state_ncomp = vars_next[lev][Vars::cons].nComp();

    const MoistureSlots& mi = solveConfig.humid_indices;
    auto verify_comps_in_state =
        [&](const char*  , const MoistureSlots::ComponentIndexList& list)
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !list.empty(), "aggregate 3D plot variable requires at least one moisture_flag species");
        for (int n = 0; n < list.size; ++n) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                list.comp[n] >= 0 && list.comp[n] < level_state_ncomp,
                "aggregate 3D plot variable names a moisture_flag component outside the state");
        }
    };

    auto stage_moist_sum = [&](const MoistureSlots::ComponentIndexList& list)
    {
        MultiFab::Copy(mf_plot_target, vars_next[lev][Vars::cons], list.comp[0], plot_comp_cursor, 1, 0);
        for (int n = 1; n < list.size; ++n) {
            MultiFab::Add(mf_plot_target, vars_next[lev][Vars::cons], list.comp[n], plot_comp_cursor, 1, 0);
        }
        MultiFab::Divide(mf_plot_target, vars_next[lev][Vars::cons], ConsDensity_comp, plot_comp_cursor, 1, 0);
        plot_comp_cursor += 1;
    };

    auto stage_moist_species = [&](const std::string& name)
    {
        const int comp = mi.component_index_of(name);
        if (containerIncludes(plot_var_list, name) && (comp >= 0)) {
            AMREX_ALWAYS_ASSERT(comp < level_state_ncomp);
            MultiFab::Copy(  mf_plot_target, vars_next[lev][Vars::cons], comp    , plot_comp_cursor, 1, 0);
            MultiFab::Divide(mf_plot_target, vars_next[lev][Vars::cons], ConsDensity_comp, plot_comp_cursor, 1, 0);
            plot_comp_cursor += 1;
        }
    };

    auto stage_moist_diagnostic = [&](const std::string& name)
    {
        const int idx = mi.moist_slot_for_var(name);
        if (containerIncludes(plot_var_list, name) && (idx >= 0)) {
            AMREX_ALWAYS_ASSERT(idx < static_cast<int>(moist_mf_list[lev].size()) &&
                                moist_mf_list[lev][idx] != nullptr);
            MultiFab::Copy(mf_plot_target, *(moist_mf_list[lev][idx]), 0, plot_comp_cursor, 1, 0);
            plot_comp_cursor += 1;
        }
    };

    BoxArray ba(vars_next[lev][Vars::cons].boxArray());
    DistributionMapping dm = vars_next[lev][Vars::cons].DistributionMap();

    for (int i = 0; i < state_var_names.size(); ++i) {
        if (containerIncludes(plot_var_list, state_var_names[i])) {
            const int conserved_comp = atmsim_plotfile::plot3d_cons_comp_of(state_var_names[i]);
            AMREX_ALWAYS_ASSERT(conserved_comp >= 0 && conserved_comp < vars_next[lev][Vars::cons].nComp());
            MultiFab::Copy(mf_plot_target,vars_next[lev][Vars::cons],conserved_comp,plot_comp_cursor,1,0);
            plot_comp_cursor++;
        }
    }

    if (containerIncludes(plot_var_list, "x_velocity")) {
        MultiFab::Copy(mf_plot_target, mf_cc_velocity[lev], 0, plot_comp_cursor, 1, 0);
        plot_comp_cursor += 1;
    }
    if (containerIncludes(plot_var_list, "y_velocity")) {
        MultiFab::Copy(mf_plot_target, mf_cc_velocity[lev], 1, plot_comp_cursor, 1, 0);
        plot_comp_cursor += 1;
    }
    if (containerIncludes(plot_var_list, "z_velocity")) {
        MultiFab::Copy(mf_plot_target, mf_cc_velocity[lev], 2, plot_comp_cursor, 1, 0);
        plot_comp_cursor += 1;
    }

    MultiFab  hydrostatic_density(background_state[lev], make_alias, ReferenceProfile::base_density_comp , 1);
    MultiFab  hydrostatic_pressure(background_state[lev], make_alias, ReferenceProfile::pbase_comp , 1);
    MultiFab th_hse_state(background_state[lev], make_alias, ReferenceProfile::base_theta_comp, 1);
    MultiFab exner_base(background_state[lev], make_alias, ReferenceProfile::ref_exner_comp, 1);
    MultiFab vap_hse_base(background_state[lev], make_alias, ReferenceProfile::base_vapor_comp, 1);

    MultiFab pressure;

    const bool requires_pressure_calc = atmsim_plotfile::plot3d_pressure_required(plot_var_list);
    if (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving) {
        if (requires_pressure_calc) {
            const bool needs_pressure_grad = (containerIncludes(plot_var_list, "dpdx") || containerIncludes(plot_var_list, "dpdy") ||
                                      containerIncludes(plot_var_list, "dpdz"));
            int ng = (needs_pressure_grad) ? ((solveConfig.terrain_mode == TerrainKind::EB) ? 3 : 1) : 0;

            pressure.define(ba,dm,1,ng);

            if (ng > 0) {
                MultiFab::Copy(pressure,hydrostatic_pressure,0,0,1,ng);
            }
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& gbx = mfi.growntilebox(IntVect(ng,ng,0));

                const Array4<Real      >& scalar_view_arr = pressure.array(mfi);
                const Array4<Real const>& cons_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
                const int vap_comp_index = mi.qv;

                ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    Real vapor_mix_for_pressure = (vap_comp_index >= 0) ? cons_state_arr(i,j,k,vap_comp_index)/cons_state_arr(i,j,k,ConsDensity_comp) : 0;
                    const Real masstheta = cons_state_arr(i,j,k,RhoPotTemp_comp);
                    scalar_view_arr(i, j, k) = getPressureFromRhoTheta(masstheta,vapor_mix_for_pressure);
                });
           }
           pressure.FillBoundary(geom[lev].periodicity());
        }
    }
    else {
        if (requires_pressure_calc) {
            pressure.define(ba,dm,1,0);
            MultiFab::Copy(pressure,hydrostatic_pressure,0,0,1,0);
        }
    }

    auto evaluate_derived = [&](const std::string& derived_label,
                                 MultiFab& input_mf,
                                 decltype(derived::derive_null)& derivation_callback)
    {
        if (containerIncludes(plot_var_list, derived_label)) {
            MultiFab dmf(mf_plot_target, make_alias, plot_comp_cursor, 1);
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(dmf, TileXYOnly()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                auto& dfab = dmf[mfi];
                auto& sfab = input_mf[mfi];
                auto& zfab = (*z_phys_center[lev])[mfi];
                derivation_callback(bx, dfab, 0, 1, sfab, zfab, Geom(lev), tnew, nullptr, lev);
            }

            plot_comp_cursor++;
        }
    };

    auto evaluate_derived_vorticity = [&](const std::string& derived_label,
                                      MultiFab& input_mf,
                                      decltype(derived::derive_vorticity_z)& derivation_callback)
    {
        if (containerIncludes(plot_var_list, derived_label)) {
            MultiFab dmf(mf_plot_target, make_alias, plot_comp_cursor, 1);
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(dmf, TileXYOnly()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                auto& dfab = dmf[mfi];
                auto& sfab = input_mf[mfi];
                auto& zfab = (*z_phys_center[lev])[mfi];
                derivation_callback(bx, dfab, 0, 1, sfab, zfab, Geom(lev), tnew, nullptr, lev,
                             &(*mapfac[lev][MapFactorField::m_x])[mfi],
                             &(*mapfac[lev][MapFactorField::m_y])[mfi]);
            }

            plot_comp_cursor++;
        }
    };


    if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
        if (containerIncludes(plot_var_list, "temp")) {
            MultiFab dmf(mf_plot_target, make_alias, plot_comp_cursor, 1);
            const Real rdOverCp = solveConfig.rdOverCp;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(dmf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.tilebox();
                const auto temp = dmf.array(mfi);
                const auto state = vars_next[lev][Vars::cons].const_array(mfi);
                const auto p0 = hydrostatic_pressure.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    const Real pottemp = state(i,j,k,RhoPotTemp_comp) /
                                       state(i,j,k,ConsDensity_comp);
                    temp(i,j,k,0) = getTempFromPressureTheta(p0(i,j,k), pottemp, rdOverCp);
                });
            }
            ++plot_comp_cursor;
        }
    } else if (mi.vapor_on()) {
        evaluate_derived("temp",        vars_next[lev][Vars::cons], derived::derive_moist_temp);
    } else {
        evaluate_derived("temp",        vars_next[lev][Vars::cons], derived::derive_temp);
    }
    evaluate_derived("pottemp",       vars_next[lev][Vars::cons], derived::derive_pot_temp);
    evaluate_derived("KE",          vars_next[lev][Vars::cons], derived::derive_KE);
    evaluate_derived("scalar",      vars_next[lev][Vars::cons], derived::derive_scalar);
    evaluate_derived("soundspeed",  vars_next[lev][Vars::cons], derived::derive_sound_speed);
    if (containerIncludes(plot_var_list, "pert_t")) {
        mf_plot_target.setVal(zero, plot_comp_cursor, 1, 0);
        if (solveConfig.disturb_type[lev] == InjectionMode::CPM) {
            MultiFab::Copy(mf_plot_target, turb_pert_obj.fluct_last[lev], 0, plot_comp_cursor, 1, 0);
        }
        ++plot_comp_cursor;
    }

    if (containerIncludes(plot_var_list, "reflectivity"))
    {
        if (solveConfig.humid_indices.has_radar_species()) {
            evaluate_derived("reflectivity",      vars_next[lev][Vars::cons], derived::derive_reflectivity);
        } else {
            mf_plot_target.setVal(zero, plot_comp_cursor, 1, 0);
            plot_comp_cursor++;
        }
    }

    if (containerIncludes(plot_var_list, "max_reflectivity"))
    {
        if (solveConfig.humid_indices.has_radar_species()) {
            evaluate_derived("max_reflectivity",  vars_next[lev][Vars::cons], derived::derive_max_reflectivity);
        } else {
            mf_plot_target.setVal(zero, plot_comp_cursor, 1, 0);
            plot_comp_cursor++;
        }
    }

    if (mi.vapor_on()) {
        evaluate_derived("precipitable"   ,  vars_next[lev][Vars::cons], derived::derive_precipitable);
    }
    evaluate_derived("unstable_cape"         ,  vars_next[lev][Vars::cons], derived::derive_most_unstable_cape);

    evaluate_derived_vorticity("vorticity_x",    mf_cc_velocity[lev], derived::derive_vorticity_x);
    evaluate_derived_vorticity("vorticity_y",    mf_cc_velocity[lev], derived::derive_vorticity_y);
    evaluate_derived_vorticity("vorticity_z",    mf_cc_velocity[lev], derived::derive_vorticity_z);
    evaluate_derived_vorticity("helicity",       mf_cc_velocity[lev], derived::derive_helicity);
    evaluate_derived_vorticity("local_helicity", mf_cc_velocity[lev], derived::derive_local_helicity);
    evaluate_derived_vorticity("vort_stretching", mf_cc_velocity[lev], derived::derive_vorticity_stretching);
    evaluate_derived_vorticity("lateral_convergence", mf_cc_velocity[lev], derived::derive_lat_conv);
    evaluate_derived("magvel",         mf_cc_velocity[lev], derived::derive_magvel);

    if (containerIncludes(plot_var_list, "divU"))
    {
        MultiFab dmf(mf_plot_target, make_alias, plot_comp_cursor, 1);
        Array<MultiFab const*, AMREX_SPACEDIM> u;
        u[0] = &(vars_next[lev][Vars::xvel]);
        u[1] = &(vars_next[lev][Vars::yvel]);
        u[2] = &(vars_next[lev][Vars::zvel]);
        MultiFab omega;
        if (SolverSettings::grid_kind == MeshType::VaryingSpacing) {
            const int klo = geom[lev].Domain().smallEnd(2);
            const int khi = geom[lev].Domain().bigEnd(2);
            const auto dxInv = geom[lev].InvCellSizeArray();
            omega.define(vars_next[lev][Vars::zvel].boxArray(), vars_next[lev][Vars::zvel].DistributionMap(), 1, 0);
            for (MFIter mfi(omega, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& tbz = mfi.tilebox();
                const Array4<      Real>& contra_vel_arr = omega.array(mfi);
                const Array4<const Real>& u_comp_view  = vars_next[lev][Vars::xvel].const_array(mfi);
                const Array4<const Real>& v_comp_view  = vars_next[lev][Vars::yvel].const_array(mfi);
                const Array4<const Real>& w_comp_view  = vars_next[lev][Vars::zvel].const_array(mfi);
                const Array4<const Real>& z_node_heights   = z_phys_nd[lev]->const_array(mfi);
                const Array4<const Real>& map_factor_u   = mapfac[lev][MapFactorField::u_x]->const_array(mfi);
                const Array4<const Real>& mf_v   = mapfac[lev][MapFactorField::v_y]->const_array(mfi);
                ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    contra_vel_arr(i,j,k) = (k <= klo  ) ? zero :
                                    (k >= khi+1) ? w_comp_view(i,j,k) :
                        ContravariantVelFromW(i,j,k,w_comp_view(i,j,k),u_comp_view,v_comp_view,map_factor_u,mf_v,z_node_heights,dxInv);
                });
            }
            u[2] = &omega;
        }
        evaluate_flux_divergence(lev, dmf, u, *mapfac[lev][MapFactorField::m_x],
                           *mapfac[lev][MapFactorField::m_y], *mapfac[lev][MapFactorField::v_x],
                           *mapfac[lev][MapFactorField::u_y], *ax[lev], *ay[lev],
                           *jacobian_cc[lev], geom[lev]);
        plot_comp_cursor += 1;
    }

    if (containerIncludes(plot_var_list, "pres_hse"))
    {
        MultiFab::Copy(mf_plot_target,hydrostatic_pressure,0,plot_comp_cursor,1,0);
        plot_comp_cursor += 1;
    }
    if (containerIncludes(plot_var_list, "dens_hse"))
    {
        MultiFab::Copy(mf_plot_target,hydrostatic_density,0,plot_comp_cursor,1,0);
        plot_comp_cursor += 1;
    }
    if (containerIncludes(plot_var_list, "theta_hse"))
    {
        MultiFab::Copy(mf_plot_target,th_hse_state,0,plot_comp_cursor,1,0);
        plot_comp_cursor += 1;
    }
    if (containerIncludes(plot_var_list, "exner_base"))
    {
        MultiFab::Copy(mf_plot_target,exner_base,0,plot_comp_cursor,1,0);
        plot_comp_cursor += 1;
    }
    if (containerIncludes(plot_var_list, "vap_hse_base"))
    {
        MultiFab::Copy(mf_plot_target,vap_hse_base,0,plot_comp_cursor,1,0);
        plot_comp_cursor += 1;
    }

    if (containerIncludes(plot_var_list, "pressure"))
    {
        if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
            MultiFab::Copy(mf_plot_target, hydrostatic_pressure, 0, plot_comp_cursor, 1, 0);
        } else {
            MultiFab::Copy(mf_plot_target, pressure, 0, plot_comp_cursor, 1, 0);
        }

        plot_comp_cursor += 1;
    }

    if (containerIncludes(plot_var_list, "pert_pres"))
    {
        if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
            MultiFab::Copy(mf_plot_target, pp_incr[lev], 0, plot_comp_cursor, 1, 0);
        } else {
            MultiFab::Copy(mf_plot_target, pressure, 0, plot_comp_cursor, 1, 0);
            MultiFab::Subtract(mf_plot_target,hydrostatic_pressure,0,plot_comp_cursor,1,IntVect{0});
        }
        plot_comp_cursor += 1;
    }

    if (containerIncludes(plot_var_list, "pert_dens"))
    {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>& cons_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
            const Array4<Real const>& ref_density_arr = hydrostatic_density.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                derived_out(i, j, k, plot_comp_cursor) = cons_state_arr(i,j,k,ConsDensity_comp) - ref_density_arr(i,j,k);
            });
        }
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "buoy_force"))
    {
        MultiFab     qt(mf_plot_target.boxArray(), mf_plot_target.DistributionMap(), 1, 1);
        MultiFab      b(mf_plot_target.boxArray(), mf_plot_target.DistributionMap(), 1, 0);
        MultiFab primitive_state(mf_plot_target.boxArray(), mf_plot_target.DistributionMap(),
                         vars_next[lev][Vars::cons].nComp()-1, 1);

        qt.setVal(0.);
        int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
        if (solveConfig.moist_physics_kind != MoistureScheme::None) {
            make_total_water(vars_next[lev][Vars::cons], qt, n_moist_total_comps);
        }
        conserved_to_primitive(vars_next[lev][Vars::cons], primitive_state, 1);

        b.setVal(0.);
        build_buoyancy(lev, vars_next[lev], primitive_state, qt, b, geom[lev], solveConfig, background_state[lev], n_moist_total_comps,
                      get_level_embedded_boundary(lev), solveConfig.compressibility_mode[lev] == CompressionMode::BaseDensityWeighted);
        MultiFab::Copy(mf_plot_target, b, 0, plot_comp_cursor, 1, 0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "equiv_theta"))
    {
        MultiFab qt(mf_plot_target.boxArray(), mf_plot_target.DistributionMap(), 1, 0);
        qt.setVal(0.);
        int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
        if (solveConfig.moist_physics_kind != MoistureScheme::None) {
            make_total_water(vars_next[lev][Vars::cons], qt, n_moist_total_comps);
        }

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>& cons_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
            const Array4<Real const>& scalar_view_arr = pressure.const_array(mfi);
            const Array4<Real const>& total_water_arr = qt.const_array(mfi);
            const int vap_comp_index = mi.qv;
            const bool basedensityweighted = solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving;
            const Real rdOverCp = solveConfig.rdOverCp;
            const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                Real qv = (vap_comp_index >= 0) ? cons_state_arr(i,j,k,vap_comp_index)/cons_state_arr(i,j,k,ConsDensity_comp) : zero;
                Real T = basedensityweighted ?
                    getTempFromPressureTheta(scalar_view_arr(i,j,k), cons_state_arr(i,j,k,RhoPotTemp_comp) /
                                    cons_state_arr(i,j,k,ConsDensity_comp), rdOverCp) :
                    getTempFromRhoRhoTheta(cons_state_arr(i,j,k,ConsDensity_comp), cons_state_arr(i,j,k,RhoPotTemp_comp), qv);
                Real fac = dry_spheat + liquid_spheat*total_water_arr(i,j,k);
                Real pv = scalar_view_arr(i,j,k) * qv / (dry_over_vapor_r + qv);
                Real sat_pressure = Real(100.0) * atmsim_satvp_water(T, saturation_formula);
                Real H = amrex::max(Real(1.e-10), amrex::min(Real(1.0), pv / sat_pressure));

                derived_out(i, j, k, plot_comp_cursor) = T*std::pow((scalar_view_arr(i,j,k) - pv)/p_0, -R_d/fac)
                                            *std::exp(-(qv*R_v/fac)*std::log(H))
                                            *std::exp(L_v*qv/(fac*T)) ;
            });
        }
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "VPD"))
    {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>& cons_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
            const Array4<Real const>& scalar_view_arr = pressure.const_array(mfi);
            const int vap_comp_index = mi.qv;
            const bool basedensityweighted = solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving;
            const Real rdOverCp = solveConfig.rdOverCp;
            const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const Real qv       = (vap_comp_index >= 0) ? cons_state_arr(i,j,k,vap_comp_index)/cons_state_arr(i,j,k,ConsDensity_comp) : zero;

                const Real T        = basedensityweighted ?
                    getTempFromPressureTheta(scalar_view_arr(i,j,k), cons_state_arr(i,j,k,RhoPotTemp_comp) /
                                    cons_state_arr(i,j,k,ConsDensity_comp), rdOverCp) :
                    getTempFromRhoRhoTheta(cons_state_arr(i,j,k,ConsDensity_comp), cons_state_arr(i,j,k,RhoPotTemp_comp), qv);
                const Real sat_pressure = Real(100.0) * atmsim_satvp_water(T, saturation_formula);

                const Real P     = scalar_view_arr(i,j,k);
                const Real actual_vapor_pressure = P * qv / (dry_over_vapor_r + qv);

                derived_out(i,j,k,plot_comp_cursor) = std::max(amrex::Real(0), sat_pressure - actual_vapor_pressure) * Real(0.001);
            });
        }
        plot_comp_cursor ++;
    }

    if ( containerIncludes(plot_var_list, "turb_total") and
         (solveConfig.turbine_array_type == WindParkKind::DiskAreaTke or solveConfig.turbine_array_type == WindParkKind::EWP or
          solveConfig.turbine_array_type == WindParkKind::UniformDisk or solveConfig.turbine_array_type == WindParkKind::BladeElemDisk) )
    {
        MultiFab::Copy(mf_plot_target,WindTurbineField[lev],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if ( containerIncludes(plot_var_list, "SMark0") and
         (solveConfig.turbine_array_type == WindParkKind::DiskAreaTke or solveConfig.turbine_array_type == WindParkKind::EWP or
          solveConfig.turbine_array_type == WindParkKind::UniformDisk or solveConfig.turbine_array_type == WindParkKind::BladeElemDisk) )
    {
        MultiFab::Copy(mf_plot_target,CellMarkers[lev],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "SMark1") and
       (solveConfig.turbine_array_type == WindParkKind::UniformDisk or solveConfig.turbine_array_type == WindParkKind::BladeElemDisk))
    {
        MultiFab::Copy(mf_plot_target,CellMarkers[lev],1,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }


    Vector<MultiFab> press_grad_temp;  press_grad_temp.resize(AMREX_SPACEDIM);
    if (containerIncludes(plot_var_list, "dpdx")       ||
        containerIncludes(plot_var_list, "dpdy")       ||
        containerIncludes(plot_var_list, "dpdz")       ||
        containerIncludes(plot_var_list, "pres_hse_x") ||
        containerIncludes(plot_var_list, "pres_hse_y"))
    {
        press_grad_temp[PressureGradIds::gpx].define(convert(ba, IntVect(1,0,0)), dm, 1, 1); press_grad_temp[PressureGradIds::gpx].setVal(0.);
        press_grad_temp[PressureGradIds::gpy].define(convert(ba, IntVect(0,1,0)), dm, 1, 1); press_grad_temp[PressureGradIds::gpy].setVal(0.);
        press_grad_temp[PressureGradIds::gpz].define(convert(ba, IntVect(0,0,1)), dm, 1, 1); press_grad_temp[PressureGradIds::gpz].setVal(0.);
    }


    if (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving) {
        if ( (containerIncludes(plot_var_list, "dpdx")) ||
             (containerIncludes(plot_var_list, "dpdy")) ||
             (containerIncludes(plot_var_list, "dpdz")) ) {
            compute_pressure_gradient(lev, pressure, geom[lev], *z_phys_center[lev].get(), mapfac[lev],
                          get_level_embedded_boundary(lev), press_grad_temp, solveConfig);
        }
    }

    if (containerIncludes(plot_var_list, "dpdx"))
    {
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real      >&   derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>&   pressure_grad_x_arr = (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) ?
                  pressure_grad[lev][PressureGradIds::gpx].array(mfi) : press_grad_temp[PressureGradIds::gpx].array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                derived_out(i ,j ,k, plot_comp_cursor) = half_value * (pressure_grad_x_arr(i+1,j,k) + pressure_grad_x_arr(i,j,k));
            });
        }
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "dpdy"))
    {
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real      >&   derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>&   pressure_grad_y_arr = (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) ?
                  pressure_grad[lev][PressureGradIds::gpy].array(mfi) : press_grad_temp[PressureGradIds::gpy].array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                derived_out(i ,j ,k, plot_comp_cursor) = half_value * (pressure_grad_y_arr(i,j+1,k) + pressure_grad_y_arr(i,j,k));
            });
        }
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "dpdz"))
    {
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real      >&  derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>&  press_grad_z_arr = (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) ?
                  pressure_grad[lev][PressureGradIds::gpz].array(mfi) : press_grad_temp[PressureGradIds::gpz].array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                derived_out(i ,j ,k, plot_comp_cursor) = half_value * (press_grad_z_arr(i,j,k+1) + press_grad_z_arr(i,j,k));
            });
        }
        plot_comp_cursor ++;
    }


    if ( (containerIncludes(plot_var_list, "pres_hse_x")) ||
         (containerIncludes(plot_var_list, "pres_hse_y")) ) {
        compute_pressure_gradient(lev, hydrostatic_pressure, geom[lev], *z_phys_center[lev].get(), mapfac[lev],
                      get_level_embedded_boundary(lev), press_grad_temp, solveConfig);
    }

    if (containerIncludes(plot_var_list, "pres_hse_x"))
    {
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real      >&  derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>&  pressure_grad_x_arr = press_grad_temp[0].array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                derived_out(i ,j ,k, plot_comp_cursor) = half_value * (pressure_grad_x_arr(i+1,j,k) + pressure_grad_x_arr(i,j,k));
            });
        }
        plot_comp_cursor += 1;
    }

    if (containerIncludes(plot_var_list, "pres_hse_y"))
    {
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real      >&  derived_out  = mf_plot_target.array(mfi);
            const Array4<Real const>&  pressure_grad_y_arr = press_grad_temp[1].array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                derived_out(i ,j ,k, plot_comp_cursor) = half_value * (pressure_grad_y_arr(i,j+1,k) + pressure_grad_y_arr(i,j,k));
            });
        }
        plot_comp_cursor += 1;
    }


    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
        if (containerIncludes(plot_var_list, "z_phys_mf"))
        {
            MultiFab::Copy(mf_plot_target,*z_phys_center[lev],0,plot_comp_cursor,1,0);
            plot_comp_cursor ++;
        }

        if (containerIncludes(plot_var_list, "detJ"))
        {
            MultiFab::Copy(mf_plot_target,*jacobian_cc[lev],0,plot_comp_cursor,1,0);
            plot_comp_cursor ++;
        }

        for (int metric_axis(0); metric_axis < 3; ++metric_axis)
        {
            const std::string metric_name = (metric_axis == 0) ? "h_xi" : ((metric_axis == 1) ? "h_eta" : "h_zeta");

            if (containerIncludes(plot_var_list, metric_name))
            {
                const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom[lev].InvCellSizeArray();
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
                {
                    const Box& bx = mfi.tilebox();
                    const Array4<Real      >& derived_out = mf_plot_target.array(mfi);
                    const Array4<Real const>& z_node_heights   = z_phys_nd[lev]->const_array(mfi);
                    if (metric_axis == 0) {
                        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                            derived_out(i,j,k,plot_comp_cursor) = Evaluate_Metric_xi_AtCellCenter  (i,j,k,dxInv,z_node_heights);
                        });
                    } else if (metric_axis == 1) {
                        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                            derived_out(i,j,k,plot_comp_cursor) = Evaluate_Metric_eta_AtCellCenter (i,j,k,dxInv,z_node_heights);
                        });
                    } else {
                        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                            derived_out(i,j,k,plot_comp_cursor) = Evaluate_Metric_zeta_AtCellCenter(i,j,k,dxInv,z_node_heights);
                        });
                    }
                }
                plot_comp_cursor ++;
            }
        }
    }

    if (containerIncludes(plot_var_list, "mapfac")) {
        amrex::Print() << "You are plotting a 3D version of mapfac; we suggest using the 2D plotfile instead" << std::endl;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            const Array4<Real>& derived_out = mf_plot_target.array(mfi);
            const Array4<Real>& mf_m   = mapfac[lev][MapFactorField::m_x]->array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
               derived_out(i ,j ,k, plot_comp_cursor) = mf_m(i,j,0);
            });
        }
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "north_mf")) {
        amrex::Print() << "You are plotting a 3D version of north_mf; we suggest using the 2D plotfile instead" << std::endl;
        if (north_mf[lev]) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                const Array4<Real>& derived_out = mf_plot_target.array(mfi);
                const Array4<Real>& data   = north_mf[lev]->array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                   derived_out(i, j, k, plot_comp_cursor) = data(i,j,0);
                });
            }
        } else {
            mf_plot_target.setVal(0.0,plot_comp_cursor,1,0);
        }
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "lon_fields")) {
        amrex::Print() << "You are plotting a 3D version of lon_fields; we suggest using the 2D plotfile instead" << std::endl;
        if (lon_fields[lev]) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                const Array4<Real>& derived_out = mf_plot_target.array(mfi);
                const Array4<Real>& data   = lon_fields[lev]->array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                   derived_out(i, j, k, plot_comp_cursor) = data(i,j,0);
                });
            }
        } else {
            mf_plot_target.setVal(0.0,plot_comp_cursor,1,0);
        }
        plot_comp_cursor++;
    }

    if (solveConfig.time_avg_velocity) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            vel_time_mean[lev] != nullptr,
            "time-average plot variables require vel_time_mean storage on every AMR level");
        const Real norm = static_cast<Real>(t_avg_count[lev]);
        auto stage_time_average = [&](const int origin_comp) {
            if (norm > Real(0.0)) {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
                {
                    const Box& bx = mfi.tilebox();
                    const Array4<Real>& derived_out = mf_plot_target.array(mfi);
                    const Array4<Real>& data   = vel_time_mean[lev]->array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                    {
                        derived_out(i ,j ,k, plot_comp_cursor) = data(i,j,k,origin_comp) / norm;
                    });
                }
            } else {
                mf_plot_target.setVal(Real(0.0), plot_comp_cursor, 1, 0);
            }
            ++plot_comp_cursor;
        };

        if (containerIncludes(plot_var_list, "u_t_avg")) stage_time_average(0);
        if (containerIncludes(plot_var_list, "v_t_avg")) stage_time_average(1);
        if (containerIncludes(plot_var_list, "w_t_avg")) stage_time_average(2);
        if (containerIncludes(plot_var_list, "umag_t_avg")) stage_time_average(3);
    }

    if (solveConfig.accumulate_mean_vars) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            interval_averages[lev] != nullptr,
            "interval-mean plot variables require storage on every AMR level");

        const Real norm = static_cast<Real>(t_mean_count[lev]);
        const Real inv_sample_count = norm > Real(0.0) ? Real(1.0) / norm : Real(0.0);

        auto stage_interval_average = [&](const int origin_comp) {
            const int dest_comp = plot_comp_cursor++;
            if (norm <= Real(0.0)) {
                mf_plot_target.setVal(Real(0.0), dest_comp, 1, 0);
                return;
            }
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(mf_plot_target, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.tilebox();
                const Array4<Real>& out = mf_plot_target.array(mfi);
                const Array4<const Real>& moments = interval_averages[lev]->const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    out(i,j,k,dest_comp) = moments(i,j,k,origin_comp) * inv_sample_count;
                });
            }
        };

        static constexpr const char* interval_avg_labels[] = {
            "u_mean", "v_mean_fab", "w_avg", "pot_temp_mean",
            "uu_mean", "vv_mean", "ww_mean", "uw_mean", "vw_mean", "wtheta_mean"
        };
        for (int origin_comp = 0; origin_comp < 10; ++origin_comp) {
            if (containerIncludes(plot_var_list, interval_avg_labels[origin_comp])) {
                stage_interval_average(origin_comp);
            }
        }

        auto stage_product_component = [&](const int moment_prod_comp,
                                    const int factor_a_comp,
                                    const int partner_comp) {
            const int dest_comp = plot_comp_cursor++;
            if (norm <= Real(0.0)) {
                mf_plot_target.setVal(Real(0.0), dest_comp, 1, 0);
                return;
            }
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(mf_plot_target, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.tilebox();
                const Array4<Real>& out = mf_plot_target.array(mfi);
                const Array4<const Real>& moments = interval_averages[lev]->const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    const Real mean_of_product = moments(i,j,k,moment_prod_comp) * inv_sample_count;
                    const Real factor_a_mean = moments(i,j,k,factor_a_comp) * inv_sample_count;
                    const Real factor_b_mean = moments(i,j,k,partner_comp) * inv_sample_count;
                    out(i,j,k,dest_comp) = mean_of_product - factor_a_mean * factor_b_mean;
                });
            }
        };

        if (containerIncludes(plot_var_list, "uu_prime")) stage_product_component(4, 0, 0);
        if (containerIncludes(plot_var_list, "vv_prime")) stage_product_component(5, 1, 1);
        if (containerIncludes(plot_var_list, "ww_prime")) stage_product_component(6, 2, 2);
        if (containerIncludes(plot_var_list, "uw_fluct")) stage_product_component(7, 0, 2);
        if (containerIncludes(plot_var_list, "vw_fluct")) stage_product_component(8, 1, 2);
        if (containerIncludes(plot_var_list, "wtheta_fluct")) stage_product_component(9, 2, 3);

        if (containerIncludes(plot_var_list, "tke_resolved")) {
            const int dest_comp = plot_comp_cursor++;
            if (norm <= Real(0.0)) {
                mf_plot_target.setVal(Real(0.0), dest_comp, 1, 0);
            } else {
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (MFIter mfi(mf_plot_target, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.tilebox();
                    const Array4<Real>& out = mf_plot_target.array(mfi);
                    const Array4<const Real>& moments = interval_averages[lev]->const_array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        const Real u_mean = moments(i,j,k,0) * inv_sample_count;
                        const Real v_mean_fab = moments(i,j,k,1) * inv_sample_count;
                        const Real w_avg = moments(i,j,k,2) * inv_sample_count;
                        const Real uu_prime = moments(i,j,k,4) * inv_sample_count - u_mean * u_mean;
                        const Real vv_prime = moments(i,j,k,5) * inv_sample_count - v_mean_fab * v_mean_fab;
                        const Real ww_prime = moments(i,j,k,6) * inv_sample_count - w_avg * w_avg;
                        out(i,j,k,dest_comp) = Real(0.5) * (uu_prime + vv_prime + ww_prime);
                    });
                }
            }
        }
    }

    const MultiFab* eta_field_ptr = nullptr;
    const bool native_shoc_diag_ready =
        solveConfig.turbSettings[lev].uses_native_closure() &&
        shoc_level_drivers[lev] &&
        shoc_level_drivers[lev]->provides_diag_fields();
    if (solveConfig.turbSettings[lev].use_eddy_diffusivity) {
        if (native_shoc_diag_ready) {
            eta_field_ptr = &shoc_level_drivers[lev]->native_diag_mf();
        } else
        {
            eta_field_ptr = turbDiffusivity_lev[lev].get();
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            eta_field_ptr != nullptr,
            "eddy-soil_vapor_diffusivity plot variables require an eddy diagnostic source");
    }

    const MultiFab* mynn_nut_source =
        (solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF_EDMF &&
         solveConfig.turbSettings[lev].mynnedmf_as_tendency &&
         edmf_level_states[lev] && edmf_level_states[lev]->initialized())
        ? &edmf_level_states[lev]->vertical_mixing_coef() : nullptr;

    if (containerIncludes(plot_var_list, "nut")) {
        MultiFab dmf(mf_plot_target, make_alias, plot_comp_cursor, 1);
        MultiFab cmf(vars_next[lev][Vars::cons], make_alias, 0, 1);
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(dmf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto       prim_state_view = dmf[mfi].array();
            auto const cons = cmf[mfi].const_array();
            auto const diff = (eta_field_ptr) ? eta_field_ptr->const_array(mfi) :
                                          Array4<const Real>{};
            const bool has_nut_src = mynn_nut_source != nullptr;
            auto const eddy_nut_arr = has_nut_src ? mynn_nut_source->const_array(mfi) : Array4<const Real>{};
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const Real rho = cons(i, j, k, ConsDensity_comp);
                const Real Kmv = has_nut_src ? eddy_nut_arr(i, j, k, 0) : diff(i, j, k, EddyCoeffIds::Viscosity_v);
                prim_state_view(i,j,k) = Kmv / rho;
            });
        }

        plot_comp_cursor++;
    }

    const MultiFab* shoc_or_host_diffusivity = native_shoc_diag_ready
        ? &shoc_level_drivers[lev]->native_diag_mf()
        : turbDiffusivity_lev[lev].get();

    MultiFab* mynn_vert_diffusivity = nullptr;
    if (solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF_EDMF &&
        solveConfig.turbSettings[lev].mynnedmf_as_tendency &&
        edmf_level_states[lev] && edmf_level_states[lev]->initialized()) {
        mynn_vert_diffusivity = &edmf_level_states[lev]->vertical_mixing_coef();
    }

    if (containerIncludes(plot_var_list, "Kmv") ||
        containerIncludes(plot_var_list, "Kmh") ||
        containerIncludes(plot_var_list, "Khv") ||
        containerIncludes(plot_var_list, "Khh") ||
        containerIncludes(plot_var_list, "Lturb")) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            shoc_or_host_diffusivity != nullptr,
            "eddy diagnostic plot variables require an eddy diagnostic source");
        if (containerIncludes(plot_var_list, "Kmh") ||
            containerIncludes(plot_var_list, "Khh")) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                turbDiffusivity_lev[lev] != nullptr,
                "horizontal eddy diagnostic plot variables require turbDiffusivity storage");
        }
        if (!native_shoc_diag_ready) {
            AMREX_ALWAYS_ASSERT(turbDiffusivity_lev[lev] != nullptr);
        }
    }

    if (containerIncludes(plot_var_list, "Kmv")) {
        if (mynn_vert_diffusivity) {
            MultiFab::Copy(mf_plot_target,*mynn_vert_diffusivity,0,plot_comp_cursor,1,0);
        } else {
            MultiFab::Copy(mf_plot_target,*shoc_or_host_diffusivity,EddyCoeffIds::Viscosity_v,plot_comp_cursor,1,0);
        }
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "Kmh")) {
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::Viscosity_h,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "Khv")) {
        if (mynn_vert_diffusivity) {
            MultiFab::Copy(mf_plot_target,*mynn_vert_diffusivity,1,plot_comp_cursor,1,0);
        } else {
            MultiFab::Copy(mf_plot_target,*shoc_or_host_diffusivity,EddyCoeffIds::PotTemp_v,plot_comp_cursor,1,0);
        }
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "Khh")) {
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::PotTemp_h,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "Lturb")) {
        MultiFab::Copy(mf_plot_target,*shoc_or_host_diffusivity,EddyCoeffIds::MixingLength,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "Rt")) {
        AMREX_ALWAYS_ASSERT(turbDiffusivity_lev[lev] != nullptr);
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::TurbReynolds,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "cmu")) {
        AMREX_ALWAYS_ASSERT(turbDiffusivity_lev[lev] != nullptr);
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::RANS_visc_coef,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "cmu_stability_ratio")) {
        AMREX_ALWAYS_ASSERT(turbDiffusivity_lev[lev] != nullptr);
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::EddyViscCoeffPrime,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "visc_cap_ratio")) {
        AMREX_ALWAYS_ASSERT(turbDiffusivity_lev[lev] != nullptr);
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::ViscLimitRatio,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "lt_N2")) {
        AMREX_ALWAYS_ASSERT(turbDiffusivity_lev[lev] != nullptr);
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::RANS_BUOY_FREQ_SQ,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "lt_shear")) {
        AMREX_ALWAYS_ASSERT(turbDiffusivity_lev[lev] != nullptr);
        MultiFab::Copy(mf_plot_target,*turbDiffusivity_lev[lev],EddyCoeffIds::ShearRate,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    auto stage_native_shoc_diagnostic = [&](const MultiFab* src) {
        if (src != nullptr) {
            MultiFab::Copy(mf_plot_target, *src, 0, plot_comp_cursor, 1, 0);
        } else {
            mf_plot_target.setVal(-999, plot_comp_cursor, 1, 0);
        }
        plot_comp_cursor ++;
    };
    if (containerIncludes(plot_var_list, "bl_height")) {
        const auto& bottom_surf_layer = m_SurfaceLayer[Orientation(Direction::z, Orientation::low)];
        const bool mynn_pblh_available = edmf_level_states[lev] && edmf_level_states[lev]->initialized();
        if (native_shoc_diag_ready) {
            stage_native_shoc_diagnostic(&shoc_level_drivers[lev]->bl_height_diag());
        } else if (mynn_pblh_available || (bottom_surf_layer && bottom_surf_layer->computes_bl_height())) {
            const MultiFab* bl_depth_mf = mynn_pblh_available ? &edmf_level_states[lev]->columns()
                                                     : bottom_surf_layer->find_pbl_depth(lev);
            const int dcomp = plot_comp_cursor;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(mf_plot_target, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.tilebox();
                auto       dst = mf_plot_target.array(mfi);
                auto const src = bl_depth_mf->const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    dst(i,j,k,dcomp) = src(i,j,0);
                });
            }
            plot_comp_cursor ++;
        } else {
            stage_native_shoc_diagnostic(nullptr);
        }
    }
    if (containerIncludes(plot_var_list, "shoc_cloud_frac")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->shoc_cloud_frac_diagnostics()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "shoc_condensate")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->shoc_cloud_liquid_diagnostics()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "shoc_condensate_var")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->shoc_cloud_liquid2_diagnostics()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "shoc_condensation")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->shoc_condensate_diagnostics()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "w_condensate_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->wqls_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "w_virt_pot_temp_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->wthv_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "w_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->w_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "liq_pot_temp_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->thl_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "qtot_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->qw_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "qtot_liq_pot_temp_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->qwthl_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "w_liq_pot_temp_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->wthl_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "w_qtot_moment")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->wqw_second_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "w3")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->w_third_moment_diag()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "stability_freq")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->stability_freq_diagnostics()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "isotropy_ratio")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->turb_isotropy_field()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "shear_production")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->shear_production_diagnostics()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "buoyancy_production")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->buoyancy_production_diagnostics()
                                    : nullptr);
    }
    if (containerIncludes(plot_var_list, "tkin_dissipation")) {
        stage_native_shoc_diagnostic(native_shoc_diag_ready
                                    ? &shoc_level_drivers[lev]->eddy_dissipation_diagnostics()
                                    : nullptr);
    }

    {
        twohalf_edmf::PblStateStore* eddy_nut_arr = (edmf_level_states[lev] && edmf_level_states[lev]->initialized())
                                      ? edmf_level_states[lev].get() : nullptr;
        MultiFab* mynn_diag_mf = eddy_nut_arr ? eddy_nut_arr->diagnostics() : nullptr;
        auto stage_mynn = [&](const MultiFab* src, int scomp) {
            if (src) {
                MultiFab::Copy(mf_plot_target, *src, scomp, plot_comp_cursor, 1, 0);
            } else {
                mf_plot_target.setVal(-999, plot_comp_cursor, 1, 0);
            }
            plot_comp_cursor ++;
        };
        auto stage_mynn_column = [&](int scomp) {
            if (!eddy_nut_arr) { mf_plot_target.setVal(-999, plot_comp_cursor, 1, 0); plot_comp_cursor ++; return; }
            const MultiFab& cols = eddy_nut_arr->columns();
            const int dcomp = plot_comp_cursor;
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(mf_plot_target, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.tilebox();
                auto       dst = mf_plot_target.array(mfi);
                auto const src = cols.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    dst(i,j,k,dcomp) = src(i,j,0,scomp);
                });
            }
            plot_comp_cursor ++;
        };
        using twohalf_edmf::StateSlot;
        using twohalf_edmf::DiagComp;
        using twohalf_edmf::ColumnSlot;
        const MultiFab* edmf_state_ptr = eddy_nut_arr ? &eddy_nut_arr->state() : nullptr;
        if (containerIncludes(plot_var_list, "mynn_cldfrac"))  { stage_mynn(edmf_state_ptr, StateSlot::pbl_cloud_fraction); }
        if (containerIncludes(plot_var_list, "mynn_qc_bl"))    { stage_mynn(edmf_state_ptr, StateSlot::bl_cloud_qc); }
        if (containerIncludes(plot_var_list, "mynn_qi_bl"))    { stage_mynn(edmf_state_ptr, StateSlot::bl_cloud_qi); }
        if (containerIncludes(plot_var_list, "mynn_edmf_a"))   { stage_mynn(mynn_diag_mf, DiagComp::updraft_frac); }
        if (containerIncludes(plot_var_list, "mynn_edmf_w"))   { stage_mynn(mynn_diag_mf, DiagComp::updraft_w); }
        if (containerIncludes(plot_var_list, "mynn_edmf_qt"))  { stage_mynn(mynn_diag_mf, DiagComp::massflux_qt); }
        if (containerIncludes(plot_var_list, "mynn_edmf_thl")) { stage_mynn(mynn_diag_mf, DiagComp::massflux_thl); }
        if (containerIncludes(plot_var_list, "mynn_edmf_qc"))  { stage_mynn(mynn_diag_mf, DiagComp::massflux_qc); }
        if (containerIncludes(plot_var_list, "mynn_uw"))       { stage_mynn(mynn_diag_mf, DiagComp::uw); }
        if (containerIncludes(plot_var_list, "mynn_vw"))       { stage_mynn(mynn_diag_mf, DiagComp::vw); }
        if (containerIncludes(plot_var_list, "mynn_wthl"))     { stage_mynn(mynn_diag_mf, DiagComp::vert_flux_thl); }
        if (containerIncludes(plot_var_list, "mynn_wqv"))      { stage_mynn(mynn_diag_mf, DiagComp::wqv); }
        if (containerIncludes(plot_var_list, "mynn_ztop"))     { stage_mynn_column(ColumnSlot::ztop_val); }
        if (containerIncludes(plot_var_list, "mynn_maxmf"))    { stage_mynn_column(ColumnSlot::max_mass_flux); }
    }
    if (containerIncludes(plot_var_list, "wall_dist_mf")) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            wall_dist_mf[lev] != nullptr,
            "wall_dist_mf plot variable requires wall-distance storage");
        MultiFab::Copy(mf_plot_target,*wall_dist_mf[lev],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "tke_sink")) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            subfilter_diss_lev[lev] != nullptr,
            "tke_sink plot variable requires density_dissip_rate storage");
        MultiFab::Copy(mf_plot_target,*subfilter_diss_lev[lev],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (mi.vapor_on()) {

        if (containerIncludes(plot_var_list, "air_density"))
        {
            const auto list = mi.nonprecip_comps();
            verify_comps_in_state("air_density", list);
            MultiFab::Copy(mf_plot_target, vars_next[lev][Vars::cons], ConsDensity_comp, plot_comp_cursor, 1, 0);
            for (int n = 0; n < list.size; ++n) {
                MultiFab::Add(mf_plot_target, vars_next[lev][Vars::cons], list.comp[n], plot_comp_cursor, 1, 0);
            }
            plot_comp_cursor += 1;
        }

        stage_moist_species("qv");
        stage_moist_species("qc");
        stage_moist_species("qi");
        stage_moist_species("qrain");
        stage_moist_species("snowfall_rate");
        stage_moist_species("qgraup");

        if (containerIncludes(plot_var_list, "qt"))
        {
            const auto list = mi.all_water_comps();
            verify_comps_in_state("qt", list);
            stage_moist_sum(list);
        }

        if (containerIncludes(plot_var_list, "qn"))
        {
            const auto list = mi.nonprecip_comps();
            verify_comps_in_state("qn", list);
            stage_moist_sum(list);
        }

        if (containerIncludes(plot_var_list, "qp"))
        {
            const auto list = mi.precip_comps();
            verify_comps_in_state("qp", list);
            stage_moist_sum(list);
        }

        if (containerIncludes(plot_var_list, "saturation_mix"))
        {
            const bool basedensityweighted = solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving;
            const Real rdOverCp = solveConfig.rdOverCp;
            const int vap_comp_index = mi.qv;
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                const Array4<Real>& derived_out  = mf_plot_target.array(mfi);
                const Array4<Real const>& scalar_view_arr = pressure.array(mfi);
                const Array4<Real const>& cons_state_arr = vars_next[lev][Vars::cons].const_array(mfi);
                const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    Real qv = cons_state_arr(i,j,k,vap_comp_index) / cons_state_arr(i,j,k,ConsDensity_comp);
                    Real T  = basedensityweighted ?
                        getTempFromPressureTheta(scalar_view_arr(i,j,k), cons_state_arr(i,j,k,RhoPotTemp_comp) /
                                        cons_state_arr(i,j,k,ConsDensity_comp), rdOverCp) :
                        getTempFromRhoRhoTheta(cons_state_arr(i,j,k,ConsDensity_comp), cons_state_arr(i,j,k,RhoPotTemp_comp), qv);
                    Real p  = scalar_view_arr(i,j,k) * Real(0.01);
                    atmsim_satq_water(T, p, derived_out(i,j,k,plot_comp_cursor), saturation_formula);
                });
            }
            plot_comp_cursor ++;
        }

        stage_moist_species("nc");
        stage_moist_species("ni");
        stage_moist_species("nr");
        stage_moist_species("ns");
        stage_moist_species("ng");
        stage_moist_species("nn");

        stage_moist_diagnostic("rain_precip_sum");
        stage_moist_diagnostic("snow_precip_sum");
        stage_moist_diagnostic("graupel_precip_sum");
        stage_moist_diagnostic("total_precip_sum");

        if (mi.humidity_slot == MoistureSlots::derived_from_state)
        {
            if (containerIncludes(plot_var_list, "rel_humidity"))
            {
                const Real rdOverCp = solveConfig.rdOverCp;
                const bool basedensityweighted = solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving;
                const int vap_comp_index = mi.qv;
                for (MFIter mfi(mf_plot_target,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.tilebox();
                    const auto derived_out = mf_plot_target.array(mfi);
                    const auto state = vars_next[lev][Vars::cons].const_array(mfi);
                    const auto p0 = hydrostatic_pressure.const_array(mfi);
                    const auto pressure_view_arr = pressure.const_array(mfi);
                    const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        const Real rho = state(i,j,k,ConsDensity_comp);
                        const Real qv = state(i,j,k,vap_comp_index) / rho;
                        const Real pottemp = state(i,j,k,RhoPotTemp_comp) / rho;
                        const Real p = basedensityweighted ? p0(i,j,k) : pressure_view_arr(i,j,k);
                        const Real T = basedensityweighted ?
                            getTempFromPressureTheta(p0(i,j,k), pottemp, rdOverCp) :
                            getTempFromRhoRhoTheta(rho, state(i,j,k,RhoPotTemp_comp), qv);
                        const Real vapor_partial_pressure = p * qv / (dry_over_vapor_r + qv);
                        derived_out(i,j,k,plot_comp_cursor) = vapor_partial_pressure /
                            (Real(100.0) * atmsim_satvp_water(T, saturation_formula));
                    });
                }
                ++plot_comp_cursor;
            }
        } else {
            stage_moist_diagnostic("rel_humidity");
        }

        stage_moist_diagnostic("condensation_rate");

    }

    if (containerIncludes(plot_var_list, "terrain_IB_mask"))
    {
        MultiFab* terrain_mask_mf = blank_mf_list[lev].get();
        MultiFab::Copy(mf_plot_target,*terrain_mask_mf,0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "ibebal_nfaces") ||
        containerIncludes(plot_var_list, "ibebal_tskin"))
    {
        MultiFab nfaces(grids[lev], dmap[lev], 1, 0);
        MultiFab skin_tmp_fab (grids[lev], dmap[lev], 1, 0);
        if (ibebal_params.enable && lev < static_cast<int>(m_ibebal.size()) && m_ibebal[lev]) {
            m_ibebal[lev]->spread_diagnostics(nfaces, skin_tmp_fab);
        } else {
            nfaces.setVal(0.0);
            skin_tmp_fab.setVal(0.0);
        }
        if (containerIncludes(plot_var_list, "ibebal_nfaces")) {
            MultiFab::Copy(mf_plot_target, nfaces, 0, plot_comp_cursor, 1, 0);
            plot_comp_cursor++;
        }
        if (containerIncludes(plot_var_list, "ibebal_tskin")) {
            MultiFab::Copy(mf_plot_target, skin_tmp_fab, 0, plot_comp_cursor, 1, 0);
            plot_comp_cursor++;
        }
    }
    for (const char* nm : {"ibseb_sw_abs", "ibseb_shadow", "ibseb_lw_net", "ibseb_f_sky", "ibebal_H", "ibseb_G"}) {
        if (!containerIncludes(plot_var_list, nm)) { continue; }
        MultiFab tmp(grids[lev], dmap[lev], 1, 0);
        if (ibebal_params.enable && lev < static_cast<int>(m_ibebal.size()) && m_ibebal[lev]) {
            const std::string s(nm);
            const auto& v = (s == "ibseb_sw_abs") ? m_ibebal[lev]->d_solar_absorbed
                          : (s == "ibseb_shadow") ? m_ibebal[lev]->d_shade_fraction
                          : (s == "ibseb_lw_net") ? m_ibebal[lev]->d_longwave_net
                          : (s == "ibebal_H")      ? m_ibebal[lev]->d_H
                          : (s == "ibseb_G")      ? m_ibebal[lev]->d_G
                          :                         m_ibebal[lev]->d_sky_view;
            m_ibebal[lev]->spread_field(v, tmp);
        } else {
            tmp.setVal(0.0);
        }
        MultiFab::Copy(mf_plot_target, tmp, 0, plot_comp_cursor, 1, 0);
        plot_comp_cursor++;
    }

    if (containerIncludes(plot_var_list, "volfrac")) {
        if ( solveConfig.terrain_mode == TerrainKind::EB ||
             solveConfig.terrain_mode == TerrainKind::BodyForcing)
        {
            MultiFab::Copy(mf_plot_target, EBFactory(lev).getVolFrac(), 0, plot_comp_cursor, 1, 0);
        } else {
            mf_plot_target.setVal(1.0, plot_comp_cursor, 1, 0);
        }
        plot_comp_cursor += 1;
    }

    if (solveConfig.radiation_type != RadiationKind::None) {
        if (containerIncludes(plot_var_list, "qsrc_sw") ||
            containerIncludes(plot_var_list, "qsrc_lw")) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                heat_rate_mf[lev] != nullptr,
                "radiativetransfer source plot variables require heat_rate_mf storage");
        }
        if (containerIncludes(plot_var_list, "qsrc_sw")) {
            MultiFab::Copy(mf_plot_target, *(heat_rate_mf[lev]), 0, plot_comp_cursor, 1, 0);
            plot_comp_cursor += 1;
        }
        if (containerIncludes(plot_var_list, "qsrc_lw")) {
            MultiFab::Copy(mf_plot_target, *(heat_rate_mf[lev]), 1, plot_comp_cursor, 1, 0);
            plot_comp_cursor += 1;
        }
    }

    const bool want_stress_comps =
        containerIncludes(plot_var_list, "Tau11") ||
        containerIncludes(plot_var_list, "Tau12") ||
        containerIncludes(plot_var_list, "StressXZ") ||
        containerIncludes(plot_var_list, "Tau21") ||
        containerIncludes(plot_var_list, "Tau22") ||
        containerIncludes(plot_var_list, "StressYZ") ||
        containerIncludes(plot_var_list, "Tau31") ||
        containerIncludes(plot_var_list, "Tau32") ||
        containerIncludes(plot_var_list, "Tau33");
    if (want_stress_comps) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            Tau[lev][StressIndex::stress_xx] != nullptr,
            "Tau plot variables require diffusion to be enabled");
    }

    if (containerIncludes(plot_var_list, "Tau11")) {
        MultiFab::Copy(mf_plot_target,*Tau[lev][StressIndex::stress_xx],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "Tau12")) {
        MultiFab::Copy(mf_plot_target,mf_cc_stress[lev],StressIndex::shear_stress_12,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "StressXZ")) {
        MultiFab::Copy(mf_plot_target,mf_cc_stress[lev],StressIndex::stress13_mf,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "Tau21")) {
        MultiFab::Copy(mf_plot_target,mf_cc_stress[lev],StressIndex::stress_yx,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "Tau22")) {
        MultiFab::Copy(mf_plot_target,*Tau[lev][StressIndex::stress_yy],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "StressYZ")) {
        MultiFab::Copy(mf_plot_target,mf_cc_stress[lev],StressIndex::stress23_mf,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "Tau31")) {
        MultiFab::Copy(mf_plot_target,mf_cc_stress[lev],StressIndex::stress_zx,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "Tau32")) {
        MultiFab::Copy(mf_plot_target,mf_cc_stress[lev],StressIndex::stress_zy,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "Tau33")) {
        MultiFab::Copy(mf_plot_target,*Tau[lev][StressIndex::stress_zz],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }

    if (containerIncludes(plot_var_list, "sfs_heat_flux1")) {
        MultiFab::Copy(mf_plot_target,mf_cc_forcing[lev],0,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "sfs_heat_flux2")) {
        MultiFab::Copy(mf_plot_target,mf_cc_forcing[lev],1,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "heat_flux_zface")) {
        MultiFab::Copy(mf_plot_target,mf_cc_forcing[lev],2,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "sfs_scalar1_flux1")) {
        MultiFab::Copy(mf_plot_target,mf_cc_forcing[lev],3,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "sfs_scalar1_flux2")) {
        MultiFab::Copy(mf_plot_target,mf_cc_forcing[lev],4,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "sfs_scalar1_flux3")) {
        MultiFab::Copy(mf_plot_target,mf_cc_forcing[lev],5,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }
    if (containerIncludes(plot_var_list, "sfs_scalar2_flux3")) {
        MultiFab::Copy(mf_plot_target,mf_cc_forcing[lev],6,plot_comp_cursor,1,0);
        plot_comp_cursor ++;
    }


    Vector<std::string> unallocated_particle_field_names;
    for (const auto& name : particleStore.pendingNames()) {
        unallocated_particle_field_names.push_back(name);
    }
    for (const auto& name : particleStore.activeNames()) {
        if (!containerIncludes(unallocated_particle_field_names, name)) {
            unallocated_particle_field_names.push_back(name);
        }
    }

    const Vector<std::string> particle_count_requests =
        atmsim_plotfile::plot3d_chosen_count_labels(plot_var_list,
                                                            unallocated_particle_field_names);
    for (const auto& name : particle_count_requests) {
        MultiFab particle_scratch_mf(mf_plot_target.boxArray(), mf_plot_target.DistributionMap(), 1, 0);
        particle_scratch_mf.setVal(0);
        if (particleStore.ContainsSpecies(name)) {
            particleStore[name]->Increment(particle_scratch_mf, lev);
        }
        MultiFab::Copy(mf_plot_target, particle_scratch_mf, 0, plot_comp_cursor, 1, 0);
        plot_comp_cursor += 1;
    }

    Vector<std::string> particle_grid_labels(0);
    particleStore.FetchMeshPlotVarNames( particle_grid_labels );

    for (int i = 0; i < particle_grid_labels.size(); i++) {
        std::string plot_var_label(particle_grid_labels[i]);
        if (containerIncludes(plot_var_list, plot_var_label) ) {
            MultiFab particle_scratch_mf(mf_plot_target.boxArray(), mf_plot_target.DistributionMap(), 1, 1);
            particle_scratch_mf.setVal(0);
            particleStore.FetchMeshPlotVar(plot_var_label, particle_scratch_mf, *z_phys_nd[lev], lev);
            MultiFab::Copy(mf_plot_target, particle_scratch_mf, 0, plot_comp_cursor, 1, 0);
            plot_comp_cursor += 1;
        }
    }

    {
        Vector<std::string> micro_plot_labels;
        micro->ListPlotVarNames(micro_plot_labels);
        for (auto& plot_label : micro_plot_labels) {
            if (containerIncludes(plot_var_list, plot_label)) {
                MultiFab particle_scratch_mf(mf_plot_target.boxArray(), mf_plot_target.DistributionMap(), 1, 1);
                particle_scratch_mf.setVal(0);
                micro->FillPlotVar(plot_label, particle_scratch_mf, lev);
                MultiFab::Copy(mf_plot_target, particle_scratch_mf, 0, plot_comp_cursor, 1, 0);
                plot_comp_cursor += 1;
            }
        }
    }




    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        plot_comp_cursor == dst_comp_count,
        "3D plotfile component assembly does not match selected variable names");
}

bool
ATMSIM::Save3DPlotFile (int which, OutputFormat plotfile_type, Vector<std::string> plot_var_list)
{
    auto dWriteElapsed0 = amrex::second();

    write_station_buffers();

    Real tnew = static_cast<Real>(t_new[0]);

    const Vector<std::string> varnames = PlotFileVarNames(plot_var_list);
    const int dst_comp_count = static_cast<int>(varnames.size());

    if (dst_comp_count == 0) return false;

    Field3DWorkspace scratch;
    PreparePlot3DWorkspace(plot_var_list, scratch);

    Vector<MultiFab> mf(finest_level+1);
    for (int lev = 0; lev <= finest_level; ++lev) {
        mf[lev].define(grids[lev], dmap[lev], dst_comp_count, 0);
    }

    Vector<MultiFab> mf_nodal(finest_level+1);
    if ( SolverSettings::grid_kind != MeshType::UniformSpacing) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            BoxArray nodal_grids(grids[lev]); nodal_grids.surroundingNodes();
            mf_nodal[lev].define(nodal_grids, dmap[lev], 3, 0);
            mf_nodal[lev].setVal(0.);
        }
    }

    Vector<MultiFab> map_factor_u(finest_level+1);
    Vector<MultiFab> mf_v(finest_level+1);
    Vector<MultiFab> mf_w(finest_level+1);
    if (m_face_plot_velocity) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            BoxArray u_face_boxes(grids[lev]); u_face_boxes.surroundingNodes(0);
            BoxArray v_face_boxes(grids[lev]); v_face_boxes.surroundingNodes(1);
            BoxArray w_face_boxes(grids[lev]); w_face_boxes.surroundingNodes(2);
            map_factor_u[lev].define(u_face_boxes, dmap[lev], 1, 0);
            mf_v[lev].define(v_face_boxes, dmap[lev], 1, 0);
            mf_w[lev].define(w_face_boxes, dmap[lev], m_face_plot_deviation ? 2 : 1, 0);
            MultiFab::Copy(map_factor_u[lev],vars_next[lev][Vars::xvel],0,0,1,0);
            MultiFab::Copy(mf_v[lev],vars_next[lev][Vars::yvel],0,0,1,0);
            MultiFab::Copy(mf_w[lev],vars_next[lev][Vars::zvel],0,0,1,0);
            if (m_face_plot_deviation) {
                mf_w[lev].setVal(zero, 1, 1, 0);
                if (solveConfig.wvel_perturb_active(lev)) {
                    MultiFab::Copy(mf_w[lev], turb_pert_obj.fluct_last[lev], 0, 1, 1, 0);
                }
            }
        }
    }

    for (int lev = 0; lev <= finest_level; ++lev) {
        PopulatePlot3DVars(lev, plot_var_list, scratch, mf[lev], dst_comp_count, tnew);
    }

    if (solveConfig.terrain_mode == TerrainKind::EB)
    {
        for (int lev = 0; lev <= finest_level; ++lev) {
            EB_set_covered(mf[lev], zero);
        }
    }

    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
        for (int lev(0); lev <= finest_level; ++lev) {
            MultiFab::Copy(mf_nodal[lev],*z_phys_nd[lev],0,2,1,0);
            Real dz = Geom()[lev].CellSizeArray()[2];
            for (MFIter mfi(mf_nodal[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.tilebox();
                Array4<Real> src_field_arr = mf_nodal[lev].array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    src_field_arr(i,j,k,2) -= k * dz;
                });
            }
        }
    }

    std::string plotfilename;
    std::string faceVelFileU;
    std::string faceVelFileV;
    std::string faceVelFileW;
    Vector<std::string> w_plot_labels = {"z_velocity_stag"};
    if (m_face_plot_deviation) { w_plot_labels.push_back("pert_w_stag"); }

    if (which == 1) {
       if (real_time_in_pltname) {
           const std::string stamp_pattern = "%Y-%m-%d_%H:%M:%S";
           plotfilename = snap3d_prefix_1+"_"+formatStamp(start_time+tnew, stamp_pattern,false);
       } else {
           plotfilename  = Concatenate(snap3d_prefix_1, istep[0], file_name_digits);
       }
       faceVelFileU = Concatenate(snap3d_prefix_1+"U", istep[0], file_name_digits);
       faceVelFileV = Concatenate(snap3d_prefix_1+"V", istep[0], file_name_digits);
       faceVelFileW = Concatenate(snap3d_prefix_1+"W", istep[0], file_name_digits);
    } else if (which == 2) {
       if (real_time_in_pltname) {
           const std::string stamp_pattern = "%Y-%m-%d_%H:%M:%S";
           plotfilename = snap3d_prefix_2+"_"+formatStamp(start_time+tnew, stamp_pattern,false);
       } else {
           plotfilename  = Concatenate(snap3d_prefix_2, istep[0], file_name_digits);
       }
       faceVelFileU = Concatenate(snap3d_prefix_2+"U", istep[0], file_name_digits);
       faceVelFileV = Concatenate(snap3d_prefix_2+"V", istep[0], file_name_digits);
       faceVelFileW = Concatenate(snap3d_prefix_2+"W", istep[0], file_name_digits);
    }

    if (which==1 && plot_land) {
        lsm.Plot_Land_Data(plotfile_type, tnew, istep, refRatio(), finest_level);
    }

    if (which==1 && plot_surf_model && m_SfcBoundaryModel) {
        m_SfcBoundaryModel->dump_plotfile(finest_level, tnew, "plt_surf_", istep, refRatio());
    }


    if (finest_level == 0)
    {
        if (plotfile_type == OutputFormat::Amrex)
        {
            Print() << "Writing native 3D plotfile " << plotfilename << "\n";
            if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
                SaveMultiLevelPlotfileWithTerrain(plotfilename, finest_level+1,
                                                   GetVecOfConstPtrs(mf),
                                                   GetVecOfConstPtrs(mf_nodal),
                                                   varnames,
                                                   Geom(), tnew, istep, refRatio());
            } else {
                WriteMultiLevelPlotfile(plotfilename, finest_level+1,
                                        GetVecOfConstPtrs(mf),
                                        varnames,
                                        Geom(), tnew, istep, refRatio());
            }
            emitJobInfo(plotfilename, atmsim_provenance::ArtifactKind::Snapshot3D,
                         istep[0], t_new[0]);

            if (m_face_plot_velocity) {
                Print() << "Writing face velocities" << std::endl;
                WriteMultiLevelPlotfile(faceVelFileU, finest_level+1,
                                        GetVecOfConstPtrs(map_factor_u),
                                        {"x_velocity_stag"},
                                        Geom(), tnew, istep, refRatio());
                WriteMultiLevelPlotfile(faceVelFileV, finest_level+1,
                                        GetVecOfConstPtrs(mf_v),
                                        {"y_velocity_stag"},
                                        Geom(), tnew, istep, refRatio());
                WriteMultiLevelPlotfile(faceVelFileW, finest_level+1,
                                        GetVecOfConstPtrs(mf_w),
                                        w_plot_labels,
                                        Geom(), tnew, istep, refRatio());
            }

            if (m_face_plot_terrain_mask &&
                (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                 solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) &&
                blank_xface_list[0]) {
                Print() << "Writing face terrain solid_mask" << std::endl;
                std::string blankFaceFileX = plotfilename; blankFaceFileX += "_terrain_blank_xface";
                std::string blankFaceFileY = plotfilename; blankFaceFileY += "_terrain_blank_yface";
                std::string blankFaceFileZ = plotfilename; blankFaceFileZ += "_terrain_blank_zface";
                WriteMultiLevelPlotfile(blankFaceFileX, finest_level+1,
                                        GetVecOfConstPtrs(blank_xface_list),
                                        {"mf_blank_xface"},
                                        Geom(), tnew, istep, refRatio());
                WriteMultiLevelPlotfile(blankFaceFileY, finest_level+1,
                                        GetVecOfConstPtrs(blank_yface_list),
                                        {"mf_blank_yface"},
                                        Geom(), tnew, istep, refRatio());
                WriteMultiLevelPlotfile(blankFaceFileZ, finest_level+1,
                                        GetVecOfConstPtrs(blank_zface_list),
                                        {"mf_blank_zface"},
                                        Geom(), tnew, istep, refRatio());
            }

            particleStore.writePlotFile(plotfilename, z_phys_nd);
        } else {
            Print() << "Writing no 3D plotfile since plotfile_type is none" << std::endl;
        }

    } else {

        if (plotfile_type == OutputFormat::Amrex) {

            if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
                SaveMultiLevelPlotfileWithTerrain(plotfilename, finest_level+1,
                                                   GetVecOfConstPtrs(mf),
                                                   GetVecOfConstPtrs(mf_nodal),
                                                   varnames,
                                                   geom, tnew, istep, ref_ratio);
            } else {
                WriteMultiLevelPlotfile(plotfilename, finest_level+1,
                                        GetVecOfConstPtrs(mf), varnames,
                                        geom, tnew, istep, ref_ratio);
            }
            if (m_face_plot_velocity) {
                Print() << "Writing face velocities" << std::endl;
                WriteMultiLevelPlotfile(faceVelFileU, finest_level+1,
                                        GetVecOfConstPtrs(map_factor_u),
                                        {"x_velocity_stag"},
                                        geom, tnew, istep, ref_ratio);
                WriteMultiLevelPlotfile(faceVelFileV, finest_level+1,
                                        GetVecOfConstPtrs(mf_v),
                                        {"y_velocity_stag"},
                                        geom, tnew, istep, ref_ratio);
                WriteMultiLevelPlotfile(faceVelFileW, finest_level+1,
                                        GetVecOfConstPtrs(mf_w),
                                        w_plot_labels,
                                        geom, tnew, istep, ref_ratio);
            }

            emitJobInfo(plotfilename, atmsim_provenance::ArtifactKind::Snapshot3D,
                         istep[0], t_new[0]);

            particleStore.writePlotFile(plotfilename, z_phys_nd);

        }
    }

    if (verbose > 0)
    {
        auto plotfile_write_secs = amrex::second() - dWriteElapsed0;
        ParallelDescriptor::ReduceRealMax(plotfile_write_secs,ParallelDescriptor::IOProcessorNumber());
        amrex::Print() << "3DPlotfile write time = " << plotfile_write_secs << " seconds." << '\n';
    }

    return true;

}

void
ATMSIM::SaveMultiLevelPlotfileWithTerrain (const std::string& plotfilename, int nlevels,
                                         const Vector<const MultiFab*>& mf,
                                         const Vector<const MultiFab*>& mf_nodal,
                                         const Vector<std::string>& varnames,
                                         const Vector<Geometry>& level_geometries,
                                         double time,
                                         const Vector<int>& level_steps,
                                         const Vector<IntVect>& rr,
                                         const std::string &versionName,
                                         const std::string &levelPrefix,
                                         const std::string &mfPrefix,
                                         const Vector<std::string>& extra_dirs) const
{
    BL_PROFILE("SaveMultiLevelPlotfileWithTerrain()");

    AMREX_ALWAYS_ASSERT(nlevels <= mf.size());
    AMREX_ALWAYS_ASSERT(nlevels <= rr.size()+1);
    AMREX_ALWAYS_ASSERT(nlevels <= level_steps.size());
    AMREX_ALWAYS_ASSERT(mf[0]->nComp() == varnames.size());

    bool callBarrier(false);
    PreBuildDirectorHierarchy(plotfilename, levelPrefix, nlevels, callBarrier);
    if (!extra_dirs.empty()) {
        for (const auto& d : extra_dirs) {
            const std::string ed = plotfilename+"/"+d;
            PreBuildDirectorHierarchy(ed, levelPrefix, nlevels, callBarrier);
        }
    }
    ParallelDescriptor::Barrier();

    if (ParallelDescriptor::MyProc() == ParallelDescriptor::NProcs()-1) {
        Vector<BoxArray> boxArrays(nlevels);
        for(int level(0); level < boxArrays.size(); ++level) {
            boxArrays[level] = mf[level]->boxArray();
        }

        auto f = [=,this]() {
            VisMF::IO_Buffer io_buffer(VisMF::IO_Buffer_Size);
            std::string HeaderFileName(plotfilename + "/Header");
            std::ofstream HeaderFile;
            HeaderFile.rdbuf()->pubsetbuf(io_buffer.dataPtr(), io_buffer.size());
            HeaderFile.open(HeaderFileName.c_str(), std::ofstream::out   |
                                                    std::ofstream::trunc |
                                                    std::ofstream::binary);
            if( ! HeaderFile.good()) FileOpenFailed(HeaderFileName);
            SaveGenericPlotfileHeaderWithTerrain(HeaderFile, nlevels, boxArrays, varnames,
                                                  level_geometries, time, level_steps, rr, versionName,
                                                  levelPrefix, mfPrefix);
        };

        if (AsyncOut::UseAsyncOut()) {
            AsyncOut::Submit(std::move(f));
        } else {
            f();
        }
    }

    std::string nodal_field_prefix = "Nu_nd";
    for (int level = 0; level <= finest_level; ++level)
    {
        if (AsyncOut::UseAsyncOut()) {
            VisMF::AsyncWrite(*mf[level],
                              MultiFabFileFullPrefix(level, plotfilename, levelPrefix, mfPrefix),
                              true);
            VisMF::AsyncWrite(*mf_nodal[level],
                              MultiFabFileFullPrefix(level, plotfilename, levelPrefix, nodal_field_prefix),
                              true);
        } else {
            const MultiFab* data;
            std::unique_ptr<MultiFab> mf_tmp;
            if (mf[level]->nGrowVect() != 0) {
                mf_tmp = std::make_unique<MultiFab>(mf[level]->boxArray(),
                                                    mf[level]->DistributionMap(),
                                                    mf[level]->nComp(), 0, MFInfo(),
                                                    mf[level]->Factory());
                MultiFab::Copy(*mf_tmp, *mf[level], 0, 0, mf[level]->nComp(), 0);
                data = mf_tmp.get();
            } else {
                data = mf[level];
            }
            VisMF::Write(*data        , MultiFabFileFullPrefix(level, plotfilename, levelPrefix, mfPrefix));
            VisMF::Write(*mf_nodal[level], MultiFabFileFullPrefix(level, plotfilename, levelPrefix, nodal_field_prefix));
        }
    }
}

void
ATMSIM::SaveGenericPlotfileHeaderWithTerrain (std::ostream &HeaderFile,
                                            int nlevels,
                                            const Vector<BoxArray> &bArray,
                                            const Vector<std::string> &varnames,
                                            const Vector<Geometry>& level_geometries,
                                            double header_time,
                                            const Vector<int>& level_steps,
                                            const Vector<IntVect>& level_refine_ratios,
                                            const std::string &versionName,
                                            const std::string &levelPrefix,
                                            const std::string &mfPrefix) const
{
    AMREX_ALWAYS_ASSERT(nlevels <= bArray.size());
    AMREX_ALWAYS_ASSERT(nlevels <= level_refine_ratios.size()+1);
    AMREX_ALWAYS_ASSERT(nlevels <= level_steps.size());

    HeaderFile.precision(17);

    HeaderFile << versionName << '\n';

    HeaderFile << varnames.size() << '\n';

    for (int ivar = 0; ivar < varnames.size(); ++ivar) {
        HeaderFile << varnames[ivar] << "\n";
    }
    HeaderFile << AMREX_SPACEDIM << '\n';
    HeaderFile << header_time << '\n';
    HeaderFile << finest_level << '\n';
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        HeaderFile << level_geometries[0].ProbLo(i) << ' ';
    }
    HeaderFile << '\n';
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        HeaderFile << level_geometries[0].ProbHi(i) << ' ';
    }
    HeaderFile << '\n';
    for (int i = 0; i < finest_level; ++i) {
        HeaderFile << level_refine_ratios[i][0] << ' ';
    }
    HeaderFile << '\n';
    for (int i = 0; i <= finest_level; ++i) {
        HeaderFile << level_geometries[i].Domain() << ' ';
    }
    HeaderFile << '\n';
    for (int i = 0; i <= finest_level; ++i) {
        HeaderFile << level_steps[i] << ' ';
    }
    HeaderFile << '\n';
    for (int i = 0; i <= finest_level; ++i) {
        for (int k = 0; k < AMREX_SPACEDIM; ++k) {
            HeaderFile << level_geometries[i].CellSize()[k] << ' ';
        }
        HeaderFile << '\n';
    }
    HeaderFile << (int) level_geometries[0].Coord() << '\n';
    HeaderFile << "0\n";

    for (int level = 0; level <= finest_level; ++level) {
        HeaderFile << level << ' ' << bArray[level].size() << ' ' << header_time << '\n';
        HeaderFile << level_steps[level] << '\n';

        const IntVect& domain_lo = level_geometries[level].Domain().smallEnd();
        for (int i = 0; i < bArray[level].size(); ++i)
        {
            const Box& b = shift(bArray[level][i], -domain_lo);
            RealBox loc = RealBox(b, level_geometries[level].CellSize(), level_geometries[level].ProbLo());
            for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                HeaderFile << loc.lo(n) << ' ' << loc.hi(n) << '\n';
            }
        }

        HeaderFile << MultiFabHeaderPath(level, levelPrefix, mfPrefix) << '\n';
    }
    HeaderFile << "1" << "\n";
    HeaderFile << "3" << "\n";
    HeaderFile << "amrexvec_nu_x" << "\n";
    HeaderFile << "amrexvec_nu_y" << "\n";
    HeaderFile << "amrexvec_nu_z" << "\n";
    std::string nodal_field_prefix = "Nu_nd";
    for (int level = 0; level <= finest_level; ++level) {
        HeaderFile << MultiFabHeaderPath(level, levelPrefix, nodal_field_prefix) << '\n';
    }
}
