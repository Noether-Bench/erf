
#include <iostream>
#include "AtmSim_Constants.H"
#include <fstream>
#include <iterator>
#include <cmath>
#include <sstream>
#include <vector>
#include <string>

#include "ATMSIM.H"
#include "ATMSIM_ReadFromMESOInput.H"
#include "AMReX_ParmParse.H"
#include "AMReX_PlotFileUtil.H"
#include "AtmSimBdyReader.H"
#include "AtmSim_RunRecord.H"
#include "AtmSim_IntervalMeansCheckpoint.H"
#include "AtmSim_CheckpointGroundTemp.H"
#include "AtmSim_CheckpointLsmData.H"
#include "AtmSim_CheckpointLandmask.H"
#include "AtmSim_PlanarBoundary.H"
#include "ATMSIM_RestartFieldLoader.H"
#include "ATMSIM_SBMAMRSeamLedger.H"
#include "ATMSIM_SBMAMRTime.H"
#include "ATMSIM_SBMStateManager.H"
#include "ATMSIM_SBMRestart.H"
#include "ATMSIM_SBMSpectralDriver.H"
#include "ATMSIM_SkinTemperature.H"
#include "ATMSIM_TerrainGeometry.H"

using namespace amrex;

namespace
{

bool lineage_warning_emitted = false;

void
save_surface_temperature_terms (const std::string& checkpointname)
{
    const std::string filename = checkpointname + "/" +
                                 atmsim_checkpoint_surface_temperature::marker_file_name;
    std::ofstream output(filename, std::ofstream::out |
                                   std::ofstream::trunc |
                                   std::ofstream::binary);
    if (!output.good()) {
        amrex::FileOpenFailed(filename);
    }
    atmsim_checkpoint_surface_temperature::save_terms_version(output);
}

}

void
ATMSIM::GotoNextLine (std::istream& is)
{
    constexpr std::streamsize bl_ignore_max { 100000 };
    is.ignore(bl_ignore_max, '\n');
}

void
ATMSIM::WriteCheckpointFile () const
{
    auto dWriteStart = amrex::second();

    write_station_buffers();


    const std::string& checkpointname = Concatenate(check_file,istep[0],file_name_digits);

    Print() << "Writing native checkpoint " << checkpointname << "\n";

    const int nlevels = finest_level+1;

    PreBuildDirectorHierarchy(checkpointname, "Level_", nlevels, true);

    if (sbm_state_mgr) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            const bool state_is_synced = sbm_state_mgr->is_defined(lev) &&
                sbm_state_mgr->new_is_ready(lev) &&
                atmsim_sbm::times_within_step(sbm_state_mgr->new_time(lev),
                                            t_new[lev], dt[lev]);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                state_is_synced && !sbm_state_mgr->step_in_progress(lev),
                "SBM checkpoint requires a synchronized accepted spectrum on every level");
        }
        for (const auto& seam_ledger : sbm_level_fluxregs) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                !seam_ledger || !seam_ledger->has_unsettled_amount(),
                "SBM checkpoint requires every interface reflux amount to be consumed");
        }
        const std::string schema_path = checkpointname + "/SBM_Schema";
        const auto& boundaries = sbm_transport_obj->domain_edge_config();
        if (ParallelDescriptor::IOProcessor()) {
            std::ofstream schema(schema_path, std::ofstream::out |
                                              std::ofstream::trunc |
                                              std::ofstream::binary);
            if (!schema.good()) FileOpenFailed(schema_path);
            schema << atmsim_sbm::restart_manifest(sbm_state_mgr->layout(),
                                              boundaries.identity(),
                                              atmsim_sbm::mixing_config_schema(
                                                  sbm_transport_obj->mixing_config(), boundaries,
                                                  sbm_transport_obj->diffusion_grid_kind()));
            if (!schema.good()) FileOpenFailed(schema_path);
            if (!boundaries.all_periodic()) {
                const std::string tally_path = checkpointname + "/SBM_BoundaryLedger";
                std::ofstream flux_tally(tally_path, std::ofstream::out |
                                                  std::ofstream::trunc |
                                                  std::ofstream::binary);
                if (!flux_tally.good()) FileOpenFailed(tally_path);
                flux_tally << sbm_transport_obj->boundary_tally().serialize();
                if (!flux_tally.good()) FileOpenFailed(tally_path);
            }
        }
        ParallelDescriptor::Barrier();
    }

    if (ParallelDescriptor::IOProcessor()) {
        save_surface_temperature_terms(checkpointname);
    }

    int state_ncomp = vars_next[0][Vars::cons].nComp();

    if (ParallelDescriptor::IOProcessor()) {

       std::string HeaderFileName(checkpointname + "/Header");
       VisMF::IO_Buffer io_buffer(VisMF::IO_Buffer_Size);
       std::ofstream HeaderFile;
       HeaderFile.rdbuf()->pubsetbuf(io_buffer.dataPtr(), io_buffer.size());
       HeaderFile.open(HeaderFileName.c_str(), std::ofstream::out   |
                                               std::ofstream::trunc |
                                               std::ofstream::binary);
       if(! HeaderFile.good()) {
           FileOpenFailed(HeaderFileName);
       }

       HeaderFile.precision(17);

       HeaderFile << "Checkpoint file for ATMSIM\n";

       HeaderFile << finest_level << "\n";


       HeaderFile << state_ncomp << "\n";

       {
           std::ofstream layout(checkpointname + "/ScalarLayout");
           layout << "nscalars " << NTRACERS << "\n";
       }

       HeaderFile << 1 << "\n";

       HeaderFile << 1 << "\n";

       HeaderFile << 1 << "\n";

       for (int i = 0; i < istep.size(); ++i) {
           HeaderFile << istep[i] << " ";
       }
       HeaderFile << "\n";

       for (int i = 0; i < dt.size(); ++i) {
           HeaderFile << dt[i] << " ";
       }
       HeaderFile << "\n";

       for (int i = 0; i < t_new.size(); ++i) {
           HeaderFile << t_new[i] << " ";
       }
       HeaderFile << "\n";

       for (int lev = 0; lev <= finest_level; ++lev) {
           boxArray(lev).writeOn(HeaderFile);
           HeaderFile << '\n';
       }

       for (int i = 0; i < t_avg_count.size(); ++i) {
           HeaderFile << t_avg_count[i] << " ";
       }
       HeaderFile << "\n";

       std::string BaseCompCountPath(checkpointname + "/num_base_state_comps");
       std::ofstream BaseCompCountStream;
       BaseCompCountStream.open(BaseCompCountPath.c_str(), std::ofstream::out   |
                                                     std::ofstream::trunc |
                                                     std::ofstream::binary);
       if(! BaseCompCountStream.good()) {
           FileOpenFailed(BaseCompCountPath);
       } else {
           BaseCompCountStream << ReferenceProfile::num_comps      << "\n";
           BaseCompCountStream << background_state[0].nGrowVect() << "\n";
       }

       if (solveConfig.land_model_type != LandModelScheme::None) {
           std::string LandStepPath(checkpointname + "/lsm_step");
           std::ofstream LandStepStream;
           LandStepStream.open(LandStepPath.c_str(), std::ofstream::out   |
                                                     std::ofstream::trunc |
                                                     std::ofstream::binary);
           if(! LandStepStream.good()) {
               FileOpenFailed(LandStepPath);
           } else {
               for (int lev = 0; lev <= finest_level; ++lev) {
                   LandStepStream << lsm.Get_Land_Step(lev) << " ";
               }
               LandStepStream << "\n";
           }
       }

       if (pinned_dt_cfl_limit && pinned_dt_input[0] > 0.0) {
           std::string FixedStepPath(checkpointname + "/pinned_dt_cfl_limit");
           std::ofstream FixedStepStream;
           FixedStepStream.open(FixedStepPath.c_str(), std::ofstream::out   |
                                                     std::ofstream::trunc |
                                                     std::ofstream::binary);
           if(! FixedStepStream.good()) {
               FileOpenFailed(FixedStepPath);
           } else {
               FixedStepStream.precision(17);
               FixedStepStream << static_cast<double>(cfl) << " " << max_level+1 << "\n";
               for (int lev = 0; lev <= max_level; ++lev) {
                   FixedStepStream << pinned_dt_input[lev] << " " << pinned_fast_dt_input[lev] << " "
                               << pinned_dt[lev]       << " " << pinned_fast_dt[lev]       << "\n";
               }
           }
       }

       if (solveConfig.auto_raise_offcenter && solveConfig.acoustic_offcenter > solveConfig.acoustic_offcenter_input) {
           std::string RaisedBetaPath(checkpointname + "/raised_beta_s");
           std::ofstream RaisedBetaStream;
           RaisedBetaStream.open(RaisedBetaPath.c_str(), std::ofstream::out   |
                                                 std::ofstream::trunc |
                                                 std::ofstream::binary);
           if(! RaisedBetaStream.good()) {
               FileOpenFailed(RaisedBetaPath);
           } else {
               RaisedBetaStream.precision(17);
               RaisedBetaStream << static_cast<double>(solveConfig.acoustic_offcenter_input)  << " "
                         << static_cast<double>(solveConfig.acoustic_offcenter_margin) << " "
                         << static_cast<double>(solveConfig.acoustic_offcenter)        << "\n";
           }
       }

       int n_sfc_faces = 0;
       for (OrientationIter oit; oit; ++oit) {
           Orientation ori = oit();
           const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
           if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
               n_sfc_faces += 1;
           }
       }
       for (OrientationIter oit; oit; ++oit) {
           Orientation ori = oit();
           if (m_SurfaceLayer[ori] && m_SurfaceLayer[ori]->mean_field_is_time_averaged()) {
               std::string face = "_" + std::to_string(ori);
               if (n_sfc_faces == 1 && static_cast<int>(ori) == Orientation::zlo()) {
                   face = "";
               }

               std::string SimilarityAvgPath(checkpointname + "/most_time_average" + face);
               std::ofstream SimilarityAvgStream;
               SimilarityAvgStream.open(SimilarityAvgPath.c_str(), std::ofstream::out   |
                                                         std::ofstream::trunc |
                                                         std::ofstream::binary);
               if(! SimilarityAvgStream.good()) {
                   FileOpenFailed(SimilarityAvgPath);
               } else {
                   SimilarityAvgStream << m_SurfaceLayer[ori]->get_num_mean_fields() << "\n";
                   SimilarityAvgStream.precision(17);
                   for (int lev = 0; lev <= finest_level; ++lev) {
                       const Vector<Real> plane_mean_vals = m_SurfaceLayer[ori]->get_mean_plane(lev);
                       SimilarityAvgStream << (m_SurfaceLayer[ori]->mean_field_is_initialized(lev) ? 1 : 0)
                                   << " " << plane_mean_vals.size();
                       for (int mean_idx(0); mean_idx < static_cast<int>(plane_mean_vals.size()); ++mean_idx) {
                           SimilarityAvgStream << " " << plane_mean_vals[mean_idx];
                       }
                       SimilarityAvgStream << "\n";
                   }
               }
           }
       }
   }

    if (solveConfig.accumulate_mean_vars && ParallelDescriptor::IOProcessor()) {
        const std::string header_path(checkpointname + "/IntervalMeansHeader");
        std::ofstream metadata(header_path, std::ofstream::out |
                                            std::ofstream::trunc |
                                            std::ofstream::binary);
        if (!metadata.good()) {
            FileOpenFailed(header_path);
        }
        metadata.precision(17);
        metadata << "ATMSIM interval means checkpoint v1\n";
        metadata << finest_level + 1 << " " << 10 << "\n";
        for (int lev = 0; lev <= finest_level; ++lev) {
            metadata << lev << " " << t_mean_count[lev] << " "
                     << interval_reset_applied << "\n";
            boxArray(lev).writeOn(metadata);
            metadata << '\n';
            const auto& pmap = dmap[lev].ProcessorMap();
            metadata << pmap.size();
            for (const int proc : pmap) {
                metadata << " " << proc;
            }
            metadata << '\n';
        }
    }

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        MultiFab cons(grids[lev],dmap[lev],state_ncomp,0);
        MultiFab::Copy(cons,vars_next[lev][Vars::cons],0,0,state_ncomp,0);
        VisMF::Write(cons, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "Cell"));

        if (sbm_state_mgr) {
            VisMF::Write(sbm_state_mgr->new_state(lev),
                         MultiFabFileFullPrefix(lev, checkpointname, "Level_", "SBMSpectrum"));
        }

        MultiFab xvel(convert(grids[lev],IntVect(1,0,0)),dmap[lev],1,0);
        MultiFab::Copy(xvel,vars_next[lev][Vars::xvel],0,0,1,0);
        VisMF::Write(xvel, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "XFace"));

        MultiFab yvel(convert(grids[lev],IntVect(0,1,0)),dmap[lev],1,0);
        MultiFab::Copy(yvel,vars_next[lev][Vars::yvel],0,0,1,0);
        VisMF::Write(yvel, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "YFace"));

        MultiFab zvel(convert(grids[lev],IntVect(0,0,1)),dmap[lev],1,0);
        MultiFab::Copy(zvel,vars_next[lev][Vars::zvel],0,0,1,0);
        VisMF::Write(zvel, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "ZFace"));

        if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
            MultiFab pressure_inc_mf(grids[lev],dmap[lev],1,0);
            MultiFab::Copy(pressure_inc_mf,pp_incr[lev],0,0,1,0);
            VisMF::Write(pressure_inc_mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "PP_Inc"));

            MultiFab gpx(convert(grids[lev],IntVect(1,0,0)),dmap[lev],1,0);
            MultiFab::Copy(gpx,pressure_grad[lev][PressureGradIds::gpx],0,0,1,0);
            VisMF::Write(gpx, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "Gpx"));

            MultiFab gpy(convert(grids[lev],IntVect(0,1,0)),dmap[lev],1,0);
            MultiFab::Copy(gpy,pressure_grad[lev][PressureGradIds::gpy],0,0,1,0);
            VisMF::Write(gpy, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "Gpy"));

            MultiFab gpz(convert(grids[lev],IntVect(0,0,1)),dmap[lev],1,0);
            MultiFab::Copy(gpz,pressure_grad[lev][PressureGradIds::gpz],0,0,1,0);
            VisMF::Write(gpz, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "Gpz"));
        }

        if (exner_upw_dir[lev][0]) {
            const char* names[AMREX_SPACEDIM] = {"PiUpwDirX", "PiUpwDirY", "PiUpwDirZ"};
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                VisMF::Write(*exner_upw_dir[lev][idim],
                             MultiFabFileFullPrefix(lev, checkpointname, "Level_", names[idim]));
            }
        }
        if (exner_src[lev]) {
            VisMF::Write(*exner_src[lev], MultiFabFileFullPrefix(lev, checkpointname, "Level_", "PiSrc"));
        }

        if (m_driver_has_air_to_sea_coupling) {
            if (!Tau.empty() && Tau[lev][StressIndex::stress13_mf]) {
                MultiFab stress13_mf(convert(grids[lev],IntVect(1,0,1)),dmap[lev],1,0);
                MultiFab::Copy(stress13_mf,*Tau[lev][StressIndex::stress13_mf],0,0,1,0);
                VisMF::Write(stress13_mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "StressXZ"));
            }
            if (!Tau.empty() && Tau[lev][StressIndex::stress23_mf]) {
                MultiFab stress23_mf(convert(grids[lev],IntVect(0,1,1)),dmap[lev],1,0);
                MultiFab::Copy(stress23_mf,*Tau[lev][StressIndex::stress23_mf],0,0,1,0);
                VisMF::Write(stress23_mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "StressYZ"));
            }
            if (!subfilter_hfx3_lev.empty() && subfilter_hfx3_lev[lev]) {
                MultiFab heat_flux_zface(convert(grids[lev],IntVect(0,0,1)),dmap[lev],1,0);
                MultiFab::Copy(heat_flux_zface,*subfilter_hfx3_lev[lev],0,0,1,0);
                VisMF::Write(heat_flux_zface, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "SFS_hfx3"));
            }
            if (!subfilter_q1fx3_lev.empty() && subfilter_q1fx3_lev[lev]) {
                MultiFab sfs_scalar1_flux3(convert(grids[lev],IntVect(0,0,1)),dmap[lev],1,0);
                MultiFab::Copy(sfs_scalar1_flux3,*subfilter_q1fx3_lev[lev],0,0,1,0);
                VisMF::Write(sfs_scalar1_flux3, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "SFS_q1fx3"));
            }
        }

        if (solveConfig.time_avg_velocity) {
            AMREX_ALWAYS_ASSERT(vel_time_mean[lev] != nullptr);
            VisMF::Write(*vel_time_mean[lev], MultiFabFileFullPrefix(lev, checkpointname, "Level_", "VelTimeAvg"));
        }

        ibebal_write_checkpoint(checkpointname, lev);

        if (solveConfig.accumulate_mean_vars) {
            AMREX_ALWAYS_ASSERT(interval_averages[lev] != nullptr);
            VisMF::Write(*interval_averages[lev],
                         MultiFabFileFullPrefix(lev, checkpointname, "Level_", "IntervalMeans"));
        }

        IntVect base_state_grow = background_state[lev].nGrowVect();
        int  comp_count_base = background_state[lev].nComp();
        MultiFab base(grids[lev],dmap[lev],comp_count_base,base_state_grow);
        MultiFab::Copy(base,background_state[lev],0,0,comp_count_base,base_state_grow);
        VisMF::Write(base, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "ReferenceProfile"));

        if (SolverSettings::grid_kind != MeshType::UniformSpacing)  {
            IntVect ng = z_phys_nd[lev]->nGrowVect();
            MultiFab phys_z_nodes(convert(grids[lev],IntVect(1,1,1)),dmap[lev],1,ng);
            MultiFab::Copy(phys_z_nodes,*z_phys_nd[lev],0,0,1,ng);
            VisMF::Write(phys_z_nodes, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "Z_Phys_nd"));
        }

        std::vector<int> moist_restart_idx;
        std::vector<std::string> moist_names;
        micro->Get_MoistField_Restart_Vars(lev, solveConfig, moist_restart_idx, moist_names);
        int moist_restart_count = static_cast<int>(moist_restart_idx.size());
        for (int var = 0; var < moist_restart_count; var++) {
            const int ncomp  = 1;
            IntVect moist_ghosts = moist_mf_list[lev][moist_restart_idx[var]]->nGrowVect();
            MultiFab moist_copy(grids[lev],dmap[lev],ncomp,moist_ghosts);
            MultiFab::Copy(moist_copy,*(moist_mf_list[lev][moist_restart_idx[var]]),0,0,ncomp,moist_ghosts);
            VisMF::Write(moist_copy, amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", moist_names[var]));
        }

        if(solveConfig.turbine_array_type == WindParkKind::DiskAreaTke or
           solveConfig.turbine_array_type == WindParkKind::EWP or
           solveConfig.turbine_array_type == WindParkKind::UniformDisk){
            IntVect turbulence_ghosts = WindTurbineField[lev].nGrowVect();
            MultiFab mf_turbine_count(grids[lev],dmap[lev],1,turbulence_ghosts);
            MultiFab::Copy(mf_turbine_count,WindTurbineField[lev],0,0,1,turbulence_ghosts);
            VisMF::Write(mf_turbine_count, amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "NumTurb"));
        }

        if (land_relaxation_model.active()) {
            land_relaxation_model.dump_checkpoint(lev, checkpointname);
        }
        rrtmgp_lsm_obj.dump_checkpoint(lev, checkpointname);

        if (solveConfig.land_model_type != LandModelScheme::None) {
            for (int ivar(0); ivar<land_store[lev].size(); ++ivar) {
                BoxArray ba = land_store[lev][ivar]->boxArray();
                DistributionMapping dm = land_store[lev][ivar]->DistributionMap();
                IntVect ng = land_store[lev][ivar]->nGrowVect();
                int nvar   = land_store[lev][ivar]->nComp();
                MultiFab land_copy(ba,dm,nvar,ng);
                MultiFab::Copy(land_copy,*(land_store[lev][ivar]),0,0,nvar,ng);
                VisMF::Write(land_copy, MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                             atmsim_checkpoint_lsm_data::lsm_entry_stem(landsurf_data_name, ivar)));
            }
            for (int flux_index(0); flux_index<land_flux[lev].size(); ++flux_index) {
                BoxArray ba = land_flux[lev][flux_index]->boxArray();
                DistributionMapping dm = land_flux[lev][flux_index]->DistributionMap();
                IntVect ng = land_flux[lev][flux_index]->nGrowVect();
                int nvar   = land_flux[lev][flux_index]->nComp();
                MultiFab land_copy(ba,dm,nvar,ng);
                MultiFab::Copy(land_copy,*(land_flux[lev][flux_index]),0,0,nvar,ng);
                VisMF::Write(land_copy, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "LsmFlux" + std::to_string(flux_index)));
            }

            if (solveConfig.land_model_type == LandModelScheme::SLM) {
                VisMF::Write(*surface_precip_mf[lev],
                             MultiFabFileFullPrefix(lev, checkpointname, "Level_", "SlmPrecip"));
            }

            if (solveConfig.land_model_type == LandModelScheme::SLM) {
                lsm.SaveSnapshot(lev, checkpointname);
            } else if (solveConfig.land_model_type == LandModelScheme::MULTIPHYS) {
                std::string LandRestartDir(checkpointname + "/landmodel_restart");
                if (ParallelDescriptor::IOProcessor()) {
                    amrex::UtilCreateDirectory(LandRestartDir, 0755);
                }
                ParallelDescriptor::Barrier();
                lsm.Write_Land_Restart(lev, LandRestartDir);
            }
        }

        if ((solveConfig.radiation_type != RadiationKind::None) && (heat_rate_mf[lev])) {
            int heating_comp_count = heat_rate_mf[lev]->nComp();
            MultiFab heating_copy(grids[lev],dmap[lev],heating_comp_count,0);
            MultiFab::Copy(heating_copy,*heat_rate_mf[lev],0,0,heating_comp_count,0);
            VisMF::Write(heating_copy, amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "Qrad"));
        }

        if (solveConfig.lagged_microphys_heating && microphys_heating[lev]) {
            VisMF::Write(*microphys_heating[lev], amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "MPHeating"));
        }

        if (shoc_level_drivers[lev] && shoc_level_drivers[lev]->has_retained_values()) {
            MultiFab shoc_retained(grids[lev],dmap[lev],ClosureDriver::RetainedSlotCount,0);
            ClosureDriver::write_retained_unknown(shoc_retained);
            shoc_level_drivers[lev]->read_retained_values(shoc_retained);
            VisMF::Write(shoc_retained, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "ShocCarried"));
        }

        IntVect ng = mapfac[lev][MapFactorField::m_x]->nGrowVect();
        MultiFab mf_m(ba2d[lev],dmap[lev],1,ng);
        MultiFab::Copy(mf_m,*mapfac[lev][MapFactorField::m_x],0,0,1,ng);
        VisMF::Write(mf_m, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "MapFactor_mx"));


        ng = mapfac[lev][MapFactorField::u_x]->nGrowVect();
        MultiFab map_factor_u(convert(ba2d[lev],IntVect(1,0,0)),dmap[lev],1,ng);
        MultiFab::Copy(map_factor_u,*mapfac[lev][MapFactorField::u_x],0,0,1,ng);
        VisMF::Write(map_factor_u, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "MapFactor_ux"));


        ng = mapfac[lev][MapFactorField::v_x]->nGrowVect();
        MultiFab mf_v(convert(ba2d[lev],IntVect(0,1,0)),dmap[lev],1,ng);
        MultiFab::Copy(mf_v,*mapfac[lev][MapFactorField::v_x],0,0,1,ng);
        VisMF::Write(mf_v, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "MapFactor_vx"));


        int n_sfc_faces = 0;
        for (OrientationIter oit; oit; ++oit) {
            Orientation ori = oit();
            const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
            if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
                n_sfc_faces += 1;
            }
        }

        for (OrientationIter oit; oit; ++oit) {
            Orientation ori = oit();
            if (m_SurfaceLayer[ori])  {
                amrex::Print() << "Writing SurfaceBoundary variables at level " << lev << " for face " << ori << std::endl;
                std::string face = "_" + std::to_string(ori);
                if (n_sfc_faces == 1 && static_cast<int>(ori) == Orientation::zlo()) {
                    face = "";
                }

                auto save_layer_field = [&] (MultiFab* src, const std::string& name) {
                    VisMF::Write(*src, MultiFabFileFullPrefix(lev, checkpointname, "Level_", name));
                };

                save_layer_field(m_SurfaceLayer[ori]->get_u_scale(lev), "Ustar" + face);
                save_layer_field(m_SurfaceLayer[ori]->get_w_scale(lev), "Wstar" + face);
                save_layer_field(m_SurfaceLayer[ori]->get_t_scale(lev), "Tstar" + face);
                save_layer_field(m_SurfaceLayer[ori]->get_q_scale(lev), "Qstar" + face);
                save_layer_field(m_SurfaceLayer[ori]->get_mo_len(lev)  , "MoLen"  + face);
                save_layer_field(m_SurfaceLayer[ori]->get_surf_q(lev), "Qsurf" + face);
                save_layer_field(m_SurfaceLayer[ori]->get_surf_theta(lev), "Tsurf" + face);
                save_layer_field(m_SurfaceLayer[ori]->find_pbl_depth(lev)  , "BL_HEIGHT"  + face);
                save_layer_field(m_SurfaceLayer[ori]->get_rough(lev)    , "Z0"    + face);
                if (m_SurfaceLayer[ori]->mean_field_is_initialized(lev)) {
                    for (int mean_idx(0); mean_idx < m_SurfaceLayer[ori]->get_num_mean_fields(); ++mean_idx) {
                        save_layer_field(m_SurfaceLayer[ori]->get_mean_field_ptr(lev,mean_idx),
                                     "MOSTAvg" + std::to_string(mean_idx) + face);
                    }
                }
            }
        }

        if (edmf_level_states[lev] && edmf_level_states[lev]->initialized()) {
            VisMF::Write(edmf_level_states[lev]->state(),
                         MultiFabFileFullPrefix(lev, checkpointname, "Level_", "MYNNEDMF_State"));
            VisMF::Write(edmf_level_states[lev]->columns(),
                         MultiFabFileFullPrefix(lev, checkpointname, "Level_", "MYNNEDMF_Columns"));
        }

        if (sst_by_lev[lev][0]) {
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab sea_temp_at_time(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                MultiFab::Copy(sea_temp_at_time,*sst_by_lev[lev][nt],0,0,1,ng);
                VisMF::Write(sea_temp_at_time, MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                                                             "SST_" + std::to_string(nt)));
            }
        }

        if (tsk_by_lev[lev][0]) {
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab skin_temp_at_time(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                MultiFab::Copy(skin_temp_at_time,*tsk_by_lev[lev][nt],0,0,1,ng);
                VisMF::Write(skin_temp_at_time, MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                                                             "TSK_" + std::to_string(nt)));
            }
        }

        {
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab landmask_at_time(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                for (MFIter mfi(landmask_at_time); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.growntilebox();
                    Array4<int>  const& src_cell_view = land_flag_lev[lev][nt]->array(mfi);
                    Array4<Real> const& target_arr = landmask_at_time.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        target_arr(i,j,k) = Real(src_cell_view(i,j,k));
                    });
                }
                VisMF::Write(landmask_at_time, MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                                                              "LMASK_" + std::to_string(nt)));

                if (vegetation_class_lev[lev][nt]) {
                    MultiFab landtype_at_time = amrex::ToMultiFab(*vegetation_class_lev[lev][nt]);
                    VisMF::Write(landtype_at_time, MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                                                                    "LANDTYPE_" + std::to_string(nt)));
                }

                if (soil_class_lev[lev][nt]) {
                    MultiFab soiltype_at_time = amrex::ToMultiFab(*soil_class_lev[lev][nt].get());
                    VisMF::Write(soiltype_at_time, MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                                                                    "SOILTYPE_" + std::to_string(nt)));
                }
            }

            if (base_lmask_lev[lev]) {
                MultiFab underlying_at_time(ba2d[lev], dmap[lev], 1, ng);
                for (MFIter mfi(underlying_at_time); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.growntilebox();
                    Array4<int>  const& src_cell_view = base_lmask_lev[lev]->array(mfi);
                    Array4<Real> const& target_arr = underlying_at_time.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        target_arr(i,j,k) = Real(src_cell_view(i,j,k));
                    });
                }
                VisMF::Write(underlying_at_time,
                             MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                                                    "LMASK_UNDERLYING_0"));
            }
        }

        if (urban_share_lev[lev][0]) {
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab urban_fraction_at_time(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                MultiFab::Copy(urban_fraction_at_time,*urban_share_lev[lev][nt],0,0,1,ng);
                VisMF::Write(urban_fraction_at_time, MultiFabFileFullPrefix(lev, checkpointname, "Level_",
                                                                  "URBAN_FRAC_" + std::to_string(nt)));
            }
        }

        IntVect ngv = ng; ngv[2] = 0;

        if (north_mf[lev] && lon_fields[lev]) {
            amrex::Print() << "Writing Lat/Lon variables at level " << lev << std::endl;
            MultiFab lat(ba2d[lev],dmap[lev],1,ngv);
            MultiFab lon(ba2d[lev],dmap[lev],1,ngv);
            MultiFab::Copy(lat,*north_mf[lev],0,0,1,ngv);
            MultiFab::Copy(lon,*lon_fields[lev],0,0,1,ngv);
            VisMF::Write(lat, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "LAT"));
            VisMF::Write(lon, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "LON"));
        }

        if (latCosine_m[lev] && sinLatMap_m[lev] && solveConfig.coriolis_var_on) {
            amrex::Print() << "Writing Coriolis factors at level " << lev << std::endl;
            MultiFab sin_lat_field(ba2d[lev],dmap[lev],1,ngv);
            MultiFab cos_lat_field(ba2d[lev],dmap[lev],1,ngv);
            MultiFab::Copy(sin_lat_field,*sinLatMap_m[lev],0,0,1,ngv);
            MultiFab::Copy(cos_lat_field,*latCosine_m[lev],0,0,1,ngv);
            VisMF::Write(sin_lat_field, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "SinPhi"));
            VisMF::Write(cos_lat_field, MultiFabFileFullPrefix(lev, checkpointname, "Level_", "CosPhi"));
        }

    }

    if (solveConfig.land_model_type == LandModelScheme::MULTIPHYS) {
        ParallelDescriptor::Barrier();
        std::vector<atmsim_meso_nest::LandRestartEntry> index_entries;
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (!lsm.uses_private_ground_driver(lev)) { continue; }
            auto level_index_rows = lsm.Get_Land_Restart_Records(lev);
            index_entries.insert(index_entries.end(), level_index_rows.begin(), level_index_rows.end());
        }
        if (ParallelDescriptor::IOProcessor() && !index_entries.empty()) {
            const std::string LandRestartDir(checkpointname + "/landmodel_restart");
            amrex::UtilCreateDirectory(LandRestartDir, 0755);
            const std::string RestartIndexPath(LandRestartDir + "/Manifest");
            std::ofstream index_out(RestartIndexPath, std::ios::out | std::ios::trunc);
            if (!index_out) {
                amrex::Abort("Failed to write LSM-MP restart manifest '" + RestartIndexPath + "'.");
            }
            index_out << atmsim_meso_nest::format_restart_index(index_entries);
            index_out.close();
        }
        ParallelDescriptor::Barrier();
    }

     meso_surface_fields.dump_checkpoint(checkpointname, finest_level+1);





    if (m_SfcBoundaryModel) {
        m_SfcBoundaryModel->SaveSnapshot(checkpointname);
    }

    if (solveConfig.immersed_momentum_ramp_delay > zero || solveConfig.immersed_momentum_ramp_duration > zero) {
        if (ParallelDescriptor::IOProcessor()) {
            const std::string filename = checkpointname + "/IFMomentumLevelCreationTime";
            std::ofstream output(filename);
            if (!output.good()) { FileOpenFailed(filename); }
            output.precision(17);
            output << level_birth_time.size() << '\n';
            for (double birth_time : level_birth_time) { output << birth_time << '\n'; }
        }
    }

    if (ParallelDescriptor::IOProcessor()) {
        std::string ZLevelsPath(checkpointname + "/zlev_vec");
        std::ofstream ZLevelsStream;
        ZLevelsStream.open(ZLevelsPath.c_str(), std::ofstream::out   |
                                                  std::ofstream::trunc |
                                                  std::ofstream::binary);
        if(! ZLevelsStream.good()) {
            FileOpenFailed(ZLevelsPath);
        } else {
            ZLevelsStream.precision(17);

            ZLevelsStream << level_heights_stag.size() << "\n";

            for (int lev = 0; lev < static_cast<int>(level_heights_stag.size()); ++lev) {
                ZLevelsStream << level_heights_stag[lev].size();
                for (int k = 0; k < static_cast<int>(level_heights_stag[lev].size()); ++k) {
                    ZLevelsStream << " " << level_heights_stag[lev][k];
                }
                ZLevelsStream << "\n";
            }

        }
    }

   particleStore.Checkpoint(checkpointname);


    emitJobInfo(checkpointname, atmsim_provenance::ArtifactKind::Checkpoint,
                 istep[0], t_new[0]);

    if (verbose > 0)
    {
        auto checkpoint_write_secs = amrex::second() - dWriteStart;
        ParallelDescriptor::ReduceRealMax(checkpoint_write_secs,ParallelDescriptor::IOProcessorNumber());
        amrex::Print() << "Checkpoint write time = " << checkpoint_write_secs << " seconds." << '\n';
    }
}

void
ATMSIM::load_chkpt_field (MultiFab& dst,
                         const std::string& mf_name,
                         int lev,
                         int scomp, int dcomp, int ncomp,
                         const IntVect& target_ghosts,
                         bool src_ghost_flag)
{
    atmsim_checkpoint::load_field_multifab(dst, mf_name, scomp, dcomp, ncomp,
                                             target_ghosts, src_ghost_flag, geom[lev].periodicity());
}

bool
ATMSIM::load_chkpt_field_opt (MultiFab& dst,
                                    const std::string& mf_name,
                                    int lev,
                                    int scomp, int dcomp, int ncomp,
                                    const IntVect& target_ghosts,
                                    bool src_ghost_flag)
{
    if (!atmsim_checkpoint::path_present_on_io(mf_name + "_H")) { return false; }
    load_chkpt_field(dst, mf_name, lev, scomp, dcomp, ncomp, target_ghosts, src_ghost_flag);
    return true;
}

void
ATMSIM::migrate_old_precip_totals (int lev)
{
    const MoistureSlots& mi = solveConfig.humid_indices;
    if (mi.total_precip_sum < 0 || mi.rain_precip_sum < 0 || mi.total_precip_sum == mi.rain_precip_sum) { return; }

    const SfcPrecipAccumFields sources = micro->Get_SurfPrecipTallyPtrs(lev);
    const Real scale_total   = sfc_precip_has_source(sources.total) ? sources.total.scale_to_kg_m2 : Real(1);
    const Real scale_liquid    = sources.rainfall_src.scale_to_kg_m2;
    const Real scale_crystal    = sources.snowfall_src.scale_to_kg_m2;
    const Real scale_soft_ice = sources.soft_ice.scale_to_kg_m2;

    const MoistureScheme moisture_kind = solveConfig.moist_physics_kind;
    const bool rain_holds_total = (moisture_kind == MoistureScheme::TwoMomentMoist) ||
                                 (moisture_kind == MoistureScheme::TwoMomentNoIce) ||
                                 (moisture_kind == MoistureScheme::SNGLMOM6) ||
                                 (moisture_kind == MoistureScheme::DBLMOM6);

    Warning("Restart checkpoint " + restart_chkfile + " predates total_precip_sum; rebuilding it at level "
            + std::to_string(lev) + (rain_holds_total
            ? " from the old rain_precip_sum, which held the total, and taking the snowfall_src and soft_ice out of rain_precip_sum"
            : " as the sum of rain_precip_sum, snow_precip_sum and graupel_precip_sum"));

    MultiFab& rainfall_mf = *moist_mf_list[lev][mi.total_precip_sum];
    MultiFab& rainfall_src      = *moist_mf_list[lev][mi.rain_precip_sum];
    const MultiFab* snowfall_src    = (mi.snow_precip_sum    >= 0) ? moist_mf_list[lev][mi.snow_precip_sum]    : nullptr;
    const MultiFab* soft_ice = (mi.graupel_precip_sum >= 0) ? moist_mf_list[lev][mi.graupel_precip_sum] : nullptr;

    for (MFIter mfi(rainfall_mf); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.fabbox();
        const auto scalar_view_arr = rainfall_mf.array(mfi);
        const auto rho_const_view = rainfall_src.array(mfi);
        const auto s_arr = (snowfall_src)    ? snowfall_src->const_array(mfi)    : Array4<const Real>{};
        const auto aux_arr = (soft_ice) ? soft_ice->const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real solid_precip = ((s_arr) ? s_arr(i,j,k) * scale_crystal    : Real(0))
                              + ((aux_arr) ? aux_arr(i,j,k) * scale_soft_ice : Real(0));
            if (rain_holds_total) {
                scalar_view_arr(i,j,k) = rho_const_view(i,j,k);
                rho_const_view(i,j,k) = amrex::max(Real(0), rho_const_view(i,j,k) * scale_total - solid_precip) / scale_liquid;
            } else {
                scalar_view_arr(i,j,k) = (rho_const_view(i,j,k) * scale_liquid + solid_precip) / scale_total;
            }
        });
    }
}

void
ATMSIM::migrate_old_surface_temp (
    int lev,
    const atmsim_checkpoint_surface_temperature::GroundTempRemapPlan& plan,
    Vector<int>& surface_pressure_ready)
{
    namespace cst = atmsim_checkpoint_surface_temperature;

    MultiFab* sst = (!sst_by_lev[lev].empty()) ? sst_by_lev[lev][0].get() : nullptr;
    MultiFab* tsk = (!tsk_by_lev[lev].empty()) ? tsk_by_lev[lev][0].get() : nullptr;
    const Real rdOverCp = solveConfig.rdOverCp;
    const Periodicity period = geom[lev].periodicity();
    const std::string level = std::to_string(lev);
    const std::string origin_note =
        (plan.provenance.origin == cst::EvidenceKind::RunRecordFile)
            ? "its job_info records that "
            : "sim." + std::string(cst::init_format_key) + " asserts that ";

    const MultiFab* surface_pres = nullptr;

    if (plan.method == cst::GroundTempRemap::InitFilePressure) {
        amrex::ignore_unused(surface_pressure_ready);
        Abort("migrate_old_surface_temp: recovering the SST and TSK with the "
              "mesoinput surface pressure needs a build with ArrayFile");
    } else if (plan.method == cst::GroundTempRemap::CheckpointPressure) {
        AMREX_ALWAYS_ASSERT(mf_surface_pressure[lev]);

        const int klo = geom[lev].Domain().smallEnd(2);
        const Real dz = geom[lev].CellSize(2);
        const MultiFab& cons = vars_next[lev][Vars::cons];
        const bool moisture_flag = solveConfig.moist_physics_kind != MoistureScheme::None;
        const bool vapor_in_state = cons.nComp() > RhoMoist1_comp;

        mf_surface_pressure[lev]->setVal(zero);
        if (lev > 0) {
            if (surface_pressure_ready[lev-1] == 0) {
                Abort("Cannot prepare legacy PreprocFiles surface pressure at level " + level +
                      ": pressure at parent level " + std::to_string(lev-1) +
                      " was not populated. The restart cannot safely migrate the SST/TSK "
                      "or prepare pressure for this aloft level.");
            }
            IntVect ng = mf_surface_pressure[lev]->nGrowVect(); ng[2] = 0;
            const IntVect ratio_2d(refRatio(lev-1)[0], refRatio(lev-1)[1], 1);
            InterpFromCoarseLevel(*mf_surface_pressure[lev], ng, IntVect(0,0,0),
                                  *mf_surface_pressure[lev-1], 0, 0, 1,
                                  geom[lev-1], geom[lev], ratio_2d, &cell_cons_interp,
                                  domain_bc_records, BoundaryFieldIds::state_bc);
        }

        BoxList ground_slab_list;
        Vector<int> ground_procs;
        Vector<int> ground_source_ids;
        const BoxArray& cons_grids = cons.boxArray();
        Gpu::DeviceScalar<atmsim_surface_temperature::ConvertFaultRecord>
            d_conv_failure(atmsim_surface_temperature::ConvertFaultRecord{});
        auto* conv_failure_ptr = d_conv_failure.dataPtr();
        for (int ib = 0; ib < cons_grids.size(); ++ib) {
            if (cons_grids[ib].smallEnd(2) != klo) { continue; }
            Box surface_patch_box = ba2d[lev][ib];
            ground_slab_list.push_back(surface_patch_box);
            ground_procs.push_back(cons.DistributionMap()[ib]);
            ground_source_ids.push_back(ib);
        }

        if (!ground_slab_list.isEmpty()) {
            BoxArray ground_grids(std::move(ground_slab_list));
            DistributionMapping ground_mapping(std::move(ground_procs));
            MultiFab ground_press_field(ground_grids, ground_mapping, 1, 0);
            for (MFIter mfi(ground_press_field); mfi.isValid(); ++mfi) {
                const int src_idx = ground_source_ids[mfi.index()];
                const auto scalar_view_arr    = ground_press_field.array(mfi);
                const auto cell_state_arr = cons.const_array(src_idx);
                const auto z_field_view    = (z_phys_nd[lev])
                    ? z_phys_nd[lev]->const_array(src_idx) : Array4<const Real>{};
                const Box bx = mfi.validbox();
                const int source_low_k = klo;
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const Real rho = cell_state_arr(i,j,source_low_k,ConsDensity_comp);
                    const Real dens_potential = cell_state_arr(i,j,source_low_k,RhoPotTemp_comp);
                    const Real dens_vapor = (moisture_flag && vapor_in_state)
                        ? cell_state_arr(i,j,source_low_k,RhoMoist1_comp) : Real(0.0);
                    const Real delta_z = (z_field_view)
                        ? Evaluate_Height_AtCellCenter(i,j,source_low_k,z_field_view) -
                          Compute_Height_OnFace(i,j,source_low_k,z_field_view)
                        : half_value*dz;
                    const auto ground_press_field =
                        atmsim_surface_temperature::infer_surface_pressure(
                            rho, dens_potential, dens_vapor, moisture_flag, vapor_in_state, delta_z);
                    if (ground_press_field.error !=
                        atmsim_surface_temperature::PressureDiagCode::none) {
                        atmsim_surface_temperature::log_conversion_failure(
                            conv_failure_ptr, true,
                            atmsim_surface_temperature::pressure_to_failure(ground_press_field.error),
                            i, j, source_low_k, rho, dens_potential, dens_vapor, Real(0.0),
                            ground_press_field.pressure, delta_z);
                    } else {
                        scalar_view_arr(i,j,k) = cst::surface_pressure_or_parent(
                            true, ground_press_field.pressure, Real(0.0));
                    }
                });
            }
            mf_surface_pressure[lev]->ParallelCopy(ground_press_field, 0, 0, 1,
                                       IntVect(0), IntVect(0), period);
        }
        Gpu::streamSynchronize();
        atmsim_surface_temperature::halt_on_conversion_fault(
            "legacy checkpoint surface-pressure recovery", lev,
            d_conv_failure.dataValue());
        mf_surface_pressure[lev]->FillBoundary(period);
        cst::extend_edge_values(*mf_surface_pressure[lev], geom[lev]);

        Gpu::DeviceScalar<int> d_invalid_pressure(0);
        auto* invalid_pressure = d_invalid_pressure.dataPtr();
        for (MFIter mfi(*mf_surface_pressure[lev], false); mfi.isValid(); ++mfi) {
            const auto pressure = mf_surface_pressure[lev]->const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (!amrex::Math::isfinite(pressure(i,j,k)) || pressure(i,j,k) <= Real(0.0)) {
                    Gpu::Atomic::Exch(invalid_pressure, 1);
                }
            });
        }
        int any_invalid_pressure = d_invalid_pressure.dataValue();
        ParallelDescriptor::ReduceIntMax(any_invalid_pressure);
        if (any_invalid_pressure != 0) {
            Abort("Cannot prepare legacy PreprocFiles surface pressure at level " + level +
                  ": one or more valid cells have no finite, positive parent or diagnosed "
                  "ground pressure. The restart cannot safely migrate the SST/TSK.");
        }
        surface_pressure_ready[lev] = 1;

        if (!sst && !tsk) { return; }

        Warning("Restart checkpoint " + restart_chkfile + " holds the SST and TSK as potential "
                "temperature, and " + origin_note + "a PreprocFiles run converted them with the "
                "surface pressure of its input, which a restart does not read. APPROXIMATE "
                "migration at level " + level + ": where this level reaches the ground, use "
                "the restarted ground-state pressure; where it is refined aloft, use the "
                "coarser level's ground pressure. This is the best available pressure "
                "policy, but the input pressure and any regrid history are absent from the "
                "checkpoint, so the original absolute temperature cannot be recovered "
                "exactly.");

        surface_pres = mf_surface_pressure[lev].get();
    } else {
        return;
    }

    bool have_sea_temp = false;
    for (int l = 0; l <= lev; ++l) {
        have_sea_temp = have_sea_temp || (!sst_by_lev[l].empty() && sst_by_lev[l][0]);
    }
    const iMultiFab* land_flag = (!land_flag_lev[lev].empty()) ? land_flag_lev[lev][0].get() : nullptr;
    const auto use = cst::restart_surface_temperature_scope(land_flag, have_sea_temp, tsk != nullptr);
    using Source = atmsim_surface_temperature::SkinTempOrigin;
    for (const auto& [field, source] : {std::pair<MultiFab*, Source>{sst, Source::sst},
                                        std::pair<MultiFab*, Source>{tsk, Source::tsk}}) {
        if (field) {
            const auto fail = cst::theta_to_absolute_temp(*field, source, use,
                                                                     *surface_pres, rdOverCp, period);
            cst::abort_on_temp_conversion_error(
                fail, source, "Restart checkpoint " + restart_chkfile + ": converting the " +
                              cst::surface_field_label(source) + " at level " + level +
                              " to absolute temperature");
        }
    }
}

void
ATMSIM::ReadCheckpointFile ()
{
    Print() << "Restart from native checkpoint " << restart_chkfile << "\n";

    if (sbm_state_mgr) {
        const std::string schema_path = restart_chkfile + "/SBM_Schema";
        if (!atmsim_checkpoint::path_present_on_io(schema_path)) {
            Abort("SBM restart is missing required exact-schema file '" + schema_path + "'");
        }
        Vector<char> schema_bytes;
        ParallelDescriptor::ReadAndBcastFile(schema_path, schema_bytes);
        const std::string saved_schema(schema_bytes.dataPtr());
        const auto& boundaries = sbm_transport_obj->domain_edge_config();
        if (!atmsim_sbm::restart_manifest_matches(sbm_state_mgr->layout(), saved_schema,
                                             boundaries.identity(),
                                             atmsim_sbm::mixing_config_schema(
                                                 sbm_transport_obj->mixing_config(), boundaries,
                                                 sbm_transport_obj->diffusion_grid_kind()))) {
            Abort("SBM restart schema does not exactly match the active spectral layout, "
                  "M3 transport, physical boundary identity and particle mixing");
        }
        if (!boundaries.all_periodic()) {
            const std::string tally_path = restart_chkfile + "/SBM_BoundaryLedger";
            if (!atmsim_checkpoint::path_present_on_io(tally_path)) {
                Abort("SBM restart is missing its boundary flux_tally '" + tally_path + "'");
            }
            Vector<char> tally_bytes;
            ParallelDescriptor::ReadAndBcastFile(tally_path, tally_bytes);
            atmsim_sbm::SBMBoundaryBudget flux_tally;
            std::string reason;
            if (!atmsim_sbm::SBMBoundaryBudget::parse(std::string(tally_bytes.dataPtr()),
                                                   sbm_state_mgr->layout().ncomp(),
                                                   flux_tally, reason)) {
                Abort("SBM restart boundary flux_tally is invalid: " + reason);
            }
            sbm_transport_obj->restore_boundary_tally(flux_tally);
        }
    }

    const auto lineage_result =
        atmsim_provenance::load_job_file(restart_chkfile + "/job_info");
    if (lineage_result.valid() &&
        lineage_result.record.artifact.written_kind == atmsim_provenance::ArtifactKind::Checkpoint) {
        run_lineage = atmsim_provenance::make_resumed_provenance(
            run_lineage, lineage_result.record, restart_chkfile);
    } else {
        if (ParallelDescriptor::IOProcessor() && !lineage_warning_emitted) {
            lineage_warning_emitted = true;
            const std::string reason = lineage_result.valid()
                ? "the provenance record has written_kind=" +
                  std::string(atmsim_provenance::artifact_kind_name(
                      lineage_result.record.artifact.written_kind)) +
                  ", not checkpoint"
                : lineage_result.diagnostic;
            Warning("Cannot recover provenance from native checkpoint '" +
                    restart_chkfile + "': " + reason +
                    ". ATMSIM will continue with incomplete provenance.");
        }
        const auto provenance_read_error = lineage_result.valid()
            ? atmsim_provenance::ProvenanceLoadStatus::WrongArtifactKind
            : lineage_result.status;
        run_lineage = atmsim_provenance::make_partial_resumed_provenance(
            run_lineage, provenance_read_error, restart_chkfile);
    }

    std::string File(restart_chkfile + "/Header");

    VisMF::IO_Buffer io_buffer(VisMF::GetIOBufferSize());

    Vector<char> fileCharPtr;
    ParallelDescriptor::ReadAndBcastFile(File, fileCharPtr);
    std::string fileCharPtrString(fileCharPtr.dataPtr());
    std::istringstream is(fileCharPtrString, std::istringstream::in);

    std::string line, word;

    int stored_comp_count_cons, stored_comp_count;

    std::getline(is, line);

    is >> finest_level;
    GotoNextLine(is);

    const bool restart_reads_mesoinput = false;
    const auto surface_temperature_route =
        atmsim_checkpoint_surface_temperature::choose_surface_temperature_path(
            atmsim_checkpoint_surface_temperature::load_surface_temperature_record(
                restart_chkfile, finest_level),
            restart_reads_mesoinput, restart_chkfile);
    if (surface_temperature_route.method ==
        atmsim_checkpoint_surface_temperature::GroundTempRemap::StopRun) {
        Abort(surface_temperature_route.reason);
    }
    Vector<int> surface_pressure_ready(finest_level+1, 0);


    is >> stored_comp_count_cons;
    GotoNextLine(is);

    is >> stored_comp_count;
    GotoNextLine(is);
    AMREX_ASSERT(stored_comp_count == 1);

    is >> stored_comp_count;
    GotoNextLine(is);
    AMREX_ASSERT(stored_comp_count == 1);

    is >> stored_comp_count;
    GotoNextLine(is);
    AMREX_ASSERT(stored_comp_count == 1);

    std::getline(is, line);
    {
        std::istringstream lis(line);
        int i = 0;
        while (lis >> word) {
            istep[i++] = std::stoi(word);
        }
    }
    m_loaded_ckpt_step = istep[0];

    std::getline(is, line);
    {
        std::istringstream lis(line);
        int i = 0;
        while (lis >> word) {
            dt[i++] = std::stod(word);
        }
    }

    std::getline(is, line);
    {
        std::istringstream lis(line);
        int i = 0;
        while (lis >> word) {
            t_new[i++] = std::stod(word);
        }
    }

    {
        std::string ZLevelsStream(restart_chkfile + "/zlev_vec");
        if (atmsim_checkpoint::path_present_on_io(ZLevelsStream)) {
            Vector<char> ZLevelsBytes;
            ParallelDescriptor::ReadAndBcastFile(ZLevelsStream, ZLevelsBytes);
            std::string ZLevelsText(ZLevelsBytes.dataPtr());
            std::istringstream isz(ZLevelsText, std::istringstream::in);

            int level_count_stored = 0;
            isz >> level_count_stored;

            for (int lev = 0; lev < level_count_stored; ++lev) {
                int stag_level_count = 0;
                isz >> stag_level_count;

                Vector<Real> levels_from_stored(stag_level_count);
                for (int k = 0; k < stag_level_count; ++k) {
                    isz >> levels_from_stored[k];
                }

                if (lev >= static_cast<int>(level_heights_stag.size())) { continue; }

                if (static_cast<int>(level_heights_stag[lev].size()) != stag_level_count) {
                    Print() << "Checkpoint holds " << stag_level_count << " staggered z levels at level "
                            << lev << " but this run expects "
                            << level_heights_stag[lev].size() << std::endl;
                    Abort("Cannot restart with a different number of cells in z");
                }

                if (SolverSettings::grid_kind == MeshType::UniformSpacing) {
                    const Real shift = geom[lev].ProbLo(2) - levels_from_stored[0];
                    if (shift != zero) {
                        Print() << "Shifting the z levels read from the checkpoint at level " << lev
                                << " by " << shift << " so that they start at geometry.prob_lo[2]"
                                << std::endl;
                        for (auto& z : levels_from_stored) { z += shift; }
                    }
                }

                level_heights_stag[lev] = levels_from_stored;

                refresh_stretched_dz(lev, level_heights_stag, stretch_dz_host, stretch_dz_dev);
            }

        }

    }

    lev0_regrid_on_restart = false;
    ba_restart.resize(finest_level+1);
    checkpoint_distmap.resize(finest_level+1);

    for (int lev = 0; lev <= finest_level; ++lev) {
        BoxArray ba;
        ba.readFrom(is);
        GotoNextLine(is);

        DistributionMapping dm { ba, ParallelDescriptor::NProcs() };

        ba_restart[lev] = ba;
        checkpoint_distmap[lev] = dm;

        BoxArray            target_grids = ba;
        DistributionMapping target_mapping = dm;

        if (lev == 0 &&
            (regrid_level_0_on_restart || ba.size() < ParallelDescriptor::NProcs()))
        {
            BoxArray new_ba = MakeBaseGrids();

            if (new_ba != ba) {
                target_grids = new_ba;
                target_mapping = DistributionMapping(new_ba);
                lev0_regrid_on_restart = true;
                Print() << "RESTART: reading level 0 onto new grids -- the checkpoint has "
                        << ba.size() << " boxes at level 0 and this run uses "
                        << new_ba.size() << std::endl;
            }
        }

        MakeNewLevelFromScratch (lev, static_cast<Real>(t_new[lev]), target_grids, target_mapping);
    }

    if (lev0_regrid_on_restart) {
        Vector<std::string> unsupported;


        if (!unsupported.empty()) {
            std::string msg("Restarting with the level-0 grids re-made -- which happens when "
                            "sim.regrid_level_0_on_restart is set, or when the restart runs on "
                            "more ranks than the checkpoint has level-0 boxes -- is not yet "
                            "supported together with:");
            for (const auto& item : unsupported) { msg += "\n  - " + item; }
            msg += "\n\nRestart on the same number of ranks the checkpoint was written with, "
                   "so that level 0 keeps its grids";
            if (regrid_level_0_on_restart) {
                msg += ", or drop sim.regrid_level_0_on_restart";
            }
            msg += ". See ATMSIM issue 4225.";
            Abort(msg);
        }
    }

    if (solveConfig.immersed_momentum_ramp_delay > zero || solveConfig.immersed_momentum_ramp_duration > zero) {
        const std::string filename = restart_chkfile + "/IFMomentumLevelCreationTime";
        if (FileExists(filename)) {
            Vector<char> chars;
            ParallelDescriptor::ReadAndBcastFile(filename, chars);
            std::istringstream input(std::string(chars.dataPtr()));
            int count = 0;
            input >> count;
            if (count != static_cast<int>(level_birth_time.size())) {
                Abort("Invalid level count in " + filename);
            }
            for (double& birth_time : level_birth_time) {
                if (!(input >> birth_time)) { Abort("Invalid creation time in " + filename); }
            }
        } else {
            for (int lev = 0; lev <= finest_level; ++lev) {
                level_birth_time[lev] = t_new[lev] -
                    solveConfig.immersed_momentum_ramp_delay - solveConfig.immersed_momentum_ramp_duration;
            }
            Print() << "NOTE: restart checkpoint has no immersed_somewhere momentum ramp state; "
                       "existing levels retain full building drag.\n";
        }
    }

    if (solveConfig.time_avg_velocity) {
        std::getline(is, line);
        std::istringstream lis(line);
        int i = 0;
        while ((i < t_avg_count.size()) && (lis >> word)) {
            t_avg_count[i++] = std::stod(word);
        }
        if (i == 0) {
            amrex::Print() << "NOTE: this checkpoint predates time-averaged velocity being "
                              "checkpointed; the running average of velocity will start over"
                           << std::endl;
        }
    }

    if (solveConfig.accumulate_mean_vars) {
        const std::string header_path(restart_chkfile + "/IntervalMeansHeader");
        if (!atmsim_checkpoint::path_present_on_io(header_path)) {
            for (int lev = 0; lev <= finest_level; ++lev) {
                AMREX_ALWAYS_ASSERT(interval_averages[lev] != nullptr);
                interval_averages[lev]->setVal(zero);
                t_mean_count[lev] = 0.0;
            }
            interval_reset_applied = atmsim_interval_means::clock_reset_state(
                solveConfig.mean_vars_restart_mode == "time", t_new[0],
                static_cast<double>(solveConfig.mean_vars_restart_time));
            if (ParallelDescriptor::IOProcessor()) {
                amrex::Print() << "WARNING: legacy checkpoint without interval-mean state; "
                                  "the averaging window starts empty.\n";
            }
        } else {
            Vector<char> header_bytes;
            ParallelDescriptor::ReadAndBcastFile(header_path, header_bytes);
            std::istringstream metadata(std::string(header_bytes.dataPtr()),
                                        std::istringstream::in);
            atmsim_interval_means::Metadata parsed_header;
            std::string header_error;
            if (!atmsim_interval_means::decode_metadata_stream(
                    metadata, parsed_header, header_error)) {
                Abort("Invalid interval-mean checkpoint metadata in '" + header_path +
                      "': " + header_error);
            }
            const std::string check_error = atmsim_interval_means::check_header(
                parsed_header, finest_level + 1, 10, ba_restart);
            if (!check_error.empty()) {
                Abort(check_error + " in '" + header_path + "'");
            }

            interval_reset_applied = atmsim_interval_means::metadata_reset_state(parsed_header);
            for (int lev = 0; lev <= finest_level; ++lev) {
                const auto& level_header = parsed_header.level[lev];

                const std::string mf_name =
                    MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "IntervalMeans");
                if (!atmsim_checkpoint::path_present_on_io(mf_name + "_H")) {
                    Abort("Interval-mean metadata exists but data is missing for level " +
                          std::to_string(lev));
                }
                AMREX_ALWAYS_ASSERT(interval_averages[lev] != nullptr);
                load_chkpt_field(*interval_averages[lev], mf_name, lev,
                                   0, 0, interval_averages[lev]->nComp(), IntVect(0));
                t_mean_count[lev] = level_header.tally_count;
            }
        }
    }

    int state_ncomp = vars_next[0][Vars::cons].nComp();

    if (sbm_state_mgr) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stored_comp_count_cons == state_ncomp,
            "SBM restart requires an exact compact core component count");
    }

    {
        int nsc = -1;
        if (ParallelDescriptor::IOProcessor()) {
            std::ifstream layout(restart_chkfile + "/ScalarLayout");
            std::string key; int n = -1;
            if (layout >> key >> n && key == "nscalars") { nsc = n; }
        }
        ParallelDescriptor::Bcast(&nsc, 1, ParallelDescriptor::IOProcessorNumber());
        const bool recorded = (nsc >= 0);
        if (!recorded) { nsc = 1; }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nsc == NTRACERS,
            ("Checkpoint " + restart_chkfile + " was written with " + std::to_string(nsc)
             + " passive scalar(s)" + (recorded ? "" : " (it records no scalar layout, so it predates the"
             " fire coupling's smoke scalar)") + " but this build has " + std::to_string(NTRACERS)
             + " (ATMSIM_USE_FIRE adds the smoke scalar, ATMSIM_ENABLE_DUST adds ATMSIM_NUM_DUST_TRACERS dust scalars);"
             " restart with a build configured like the one that wrote it").c_str());
    }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE((stored_comp_count_cons==state_ncomp) || ((stored_comp_count_cons-1)==state_ncomp),
        ("Checkpoint has " + std::to_string(stored_comp_count_cons) + " conserved components, this build "
         + std::to_string(state_ncomp) + ": was it written by a build with other modules (fire, dust, humidity_in)?").c_str());
    int comp_count_base_read = 3;
    IntVect base_state_grow = IntVect{1};
    {
         std::string BaseCompCountStream(restart_chkfile + "/num_base_state_comps");

         if (atmsim_checkpoint::path_present_on_io(BaseCompCountStream))
         {
             Vector<char> BaseCompCountBytes;
             ParallelDescriptor::ReadAndBcastFile(BaseCompCountStream, BaseCompCountBytes);
             std::string BaseCompCountText(BaseCompCountBytes.dataPtr());

             std::istringstream isb(BaseCompCountText, std::istringstream::in);
             isb >> comp_count_base_read;
             isb >> base_state_grow;
         }
    }

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        if ((stored_comp_count_cons-1)==state_ncomp) {
            MultiFab cons(ba_restart[lev],checkpoint_distmap[lev],stored_comp_count_cons,0);
            VisMF::Read(cons, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Cell"));

            vars_next[lev][Vars::cons].ParallelCopy(cons,0,0,(RhoTurbEnergy_comp+1),IntVect(0),IntVect(0));

            if ( (solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF) ||
                 (solveConfig.turbSettings[lev].pbl_scheme == LayerScheme::TWOHALF_EDMF) ) {
                vars_next[lev][Vars::cons].ParallelCopy(cons,(RhoTurbEnergy_comp+1),RhoTurbEnergy_comp,1,IntVect(0),IntVect(0));
                vars_next[lev][Vars::cons].mult(half_value,RhoTurbEnergy_comp,1,0);
            }

            int comp_count_rest = state_ncomp - (RhoTurbEnergy_comp + 1);
            vars_next[lev][Vars::cons].ParallelCopy(cons,(RhoTurbEnergy_comp+2),(RhoTurbEnergy_comp+1),comp_count_rest,IntVect(0),IntVect(0));

            vars_next[lev][Vars::cons].setBndry(sentinel_large_value);
        } else {
            MultiFab cons(ba_restart[lev],checkpoint_distmap[lev],state_ncomp,0);
            VisMF::Read(cons, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Cell"));
            vars_next[lev][Vars::cons].ParallelCopy(cons,0,0,state_ncomp,IntVect(0),IntVect(0));
            vars_next[lev][Vars::cons].setBndry(sentinel_large_value);
        }

        if (edmf_level_states[lev]) {
            const std::string stat_path  = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "MYNNEDMF_State");
            const std::string column_path = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "MYNNEDMF_Columns");
            if (FileExists(stat_path + "_H") && FileExists(column_path + "_H")) {
                MultiFab stored_stat, stored_column;
                VisMF::Read(stored_stat, stat_path);
                VisMF::Read(stored_column, column_path);
                edmf_level_states[lev]->restore(vars_next[lev][Vars::cons].boxArray(),
                                             vars_next[lev][Vars::cons].DistributionMap(),
                                             stored_stat, stored_column);
            } else {
                amrex::Print() << "NOTE: this checkpoint does not carry the MYNN-EDMF state at level "
                               << lev << "; it will be initialized afresh" << std::endl;
            }
        }

        if (sbm_state_mgr) {
            const std::string spectrum_path =
                MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "SBMSpectrum");
            if (!atmsim_checkpoint::path_present_on_io(spectrum_path + "_H")) {
                Abort("SBM restart is missing authoritative spectrum for level " + std::to_string(lev));
            }
            auto& spectrum = sbm_state_mgr->writable_init_state(lev);
            load_chkpt_field(spectrum, spectrum_path, lev, 0, 0, spectrum.nComp(),
                               spectrum.nGrowVect(),  true);
            std::string state_problem;
            if (!atmsim_sbm::authoritative_state_acceptable(
                    spectrum, sbm_state_mgr->layout(), lev, &state_problem)) {
                Abort(state_problem);
            }
            const int qc = solveConfig.humid_indices.qc;
            const int qr = solveConfig.humid_indices.qr;
            const atmsim_sbm::SBMCloudRainSplit projection(sbm_state_mgr->layout());
            if (!atmsim_sbm::restart_core_agrees(
                    spectrum, vars_next[lev][Vars::cons], projection, qc, qr)) {
                Abort("SBM restart compact qc/qr do not match the persisted authoritative spectrum");
            }
            sbm_state_mgr->fill_core_from_state(lev, vars_next[lev][Vars::cons], qc, qr);
        }

        MultiFab xvel(convert(ba_restart[lev],IntVect(1,0,0)),checkpoint_distmap[lev],1,0);
        VisMF::Read(xvel, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "XFace"));
        vars_next[lev][Vars::xvel].ParallelCopy(xvel,0,0,1,IntVect(0),IntVect(0));
        vars_next[lev][Vars::xvel].setBndry(sentinel_large_value);

        MultiFab yvel(convert(ba_restart[lev],IntVect(0,1,0)),checkpoint_distmap[lev],1,0);
        VisMF::Read(yvel, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "YFace"));
        vars_next[lev][Vars::yvel].ParallelCopy(yvel,0,0,1,IntVect(0),IntVect(0));
        vars_next[lev][Vars::yvel].setBndry(sentinel_large_value);

        MultiFab zvel(convert(ba_restart[lev],IntVect(0,0,1)),checkpoint_distmap[lev],1,0);
        VisMF::Read(zvel, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "ZFace"));
        vars_next[lev][Vars::zvel].ParallelCopy(zvel,0,0,1,IntVect(0),IntVect(0));
        vars_next[lev][Vars::zvel].setBndry(sentinel_large_value);

        if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) {
            MultiFab pressure_inc_mf(ba_restart[lev],checkpoint_distmap[lev],1,0);
            VisMF::Read(pressure_inc_mf, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "PP_Inc"));
            pp_incr[lev].ParallelCopy(pressure_inc_mf,0,0,1,IntVect(0),IntVect(0));
            pp_incr[lev].FillBoundary(geom[lev].periodicity());

            MultiFab gpx(convert(ba_restart[lev],IntVect(1,0,0)),checkpoint_distmap[lev],1,0);
            VisMF::Read(gpx, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Gpx"));
            pressure_grad[lev][PressureGradIds::gpx].ParallelCopy(gpx,0,0,1,IntVect(0),IntVect(0));
            pressure_grad[lev][PressureGradIds::gpx].FillBoundary(geom[lev].periodicity());

            MultiFab gpy(convert(ba_restart[lev],IntVect(0,1,0)),checkpoint_distmap[lev],1,0);
            VisMF::Read(gpy, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Gpy"));
            pressure_grad[lev][PressureGradIds::gpy].ParallelCopy(gpy,0,0,1,IntVect(0),IntVect(0));
            pressure_grad[lev][PressureGradIds::gpy].FillBoundary(geom[lev].periodicity());

            MultiFab gpz(convert(ba_restart[lev],IntVect(0,0,1)),checkpoint_distmap[lev],1,0);
            VisMF::Read(gpz, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Gpz"));
            pressure_grad[lev][PressureGradIds::gpz].ParallelCopy(gpz,0,0,1,IntVect(0),IntVect(0));
            pressure_grad[lev][PressureGradIds::gpz].FillBoundary(geom[lev].periodicity());
        }

        if (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted &&
            solveConfig.terrain_mode != TerrainKind::EB) {
            setup_upwind_direction(lev);
            const char* names[AMREX_SPACEDIM] = {"PiUpwDirX", "PiUpwDirY", "PiUpwDirZ"};
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                if (!load_chkpt_field_opt(*exner_upw_dir[lev][idim],
                                                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", names[idim]),
                                                   lev, 0, 0, 1, IntVect(0), false)) {
                    amrex::Print() << "WARNING: checkpoint has no " << names[idim] << " at level " << lev
                                   << "; the pseudo-incompressible upwind direction starts centered" << std::endl;
                }
            }
            exner_src[lev] = std::make_unique<MultiFab>(grids[lev], dmap[lev], 1, 0);
            exner_src[lev]->setVal(zero);
            if (!load_chkpt_field_opt(*exner_src[lev],
                                               MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "PiSrc"),
                                               lev, 0, 0, 1, IntVect(0), false)) {
                amrex::Print() << "WARNING: checkpoint has no PiSrc at level " << lev
                               << "; the first pseudo-incompressible projection takes Q = 0" << std::endl;
            }
        }

        if (m_driver_has_air_to_sea_coupling) {
            bool any_restored = false;
            bool any_missing  = false;

            auto load_if_exists = [&] (MultiFab* dst, const char* tag, const IntVect& ixtype)
            {
                if (dst == nullptr) { return; }
                const std::string name =
                    MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", tag);
                if (atmsim_checkpoint::path_present_on_io(name + "_H")) {
                    MultiFab tmp(convert(ba_restart[lev],ixtype),checkpoint_distmap[lev],1,0);
                    VisMF::Read(tmp, name);
                    dst->ParallelCopy(tmp,0,0,1,IntVect(0),IntVect(0));
                    dst->FillBoundary(geom[lev].periodicity());
                    any_restored = true;
                } else {
                    any_missing = true;
                }
            };

            load_if_exists(Tau.empty() ? nullptr : Tau[lev][StressIndex::stress13_mf].get(),
                            "StressXZ", IntVect(1,0,1));
            load_if_exists(Tau.empty() ? nullptr : Tau[lev][StressIndex::stress23_mf].get(),
                            "StressYZ", IntVect(0,1,1));
            load_if_exists(subfilter_hfx3_lev.empty() ? nullptr : subfilter_hfx3_lev[lev].get(),
                            "SFS_hfx3", IntVect(0,0,1));
            load_if_exists(subfilter_q1fx3_lev.empty() ? nullptr : subfilter_q1fx3_lev[lev].get(),
                            "SFS_q1fx3", IntVect(0,0,1));

            if (any_missing && !any_restored) {
                amrex::Print() << "WARNING: restart checkpoint carries no surface fluxes "
                               << "for level " << lev << ". In flux-passing coupled mode "
                               << "the ocean_vel will be driven by zero wind stress and zero "
                               << "heat flux until the first atmosphere advance. Re-run "
                               << "from a checkpoint written with flux output, or expect "
                               << "the first ocean_vel step to be unforced." << std::endl;
            }
        }

        if (solveConfig.time_avg_velocity) {
            AMREX_ALWAYS_ASSERT(vel_time_mean[lev] != nullptr);
            const std::string vel_avg_path =
                MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "VelTimeAvg");
            if (load_chkpt_field_opt(*vel_time_mean[lev], vel_avg_path, lev,
                                              0, 0, vel_time_mean[lev]->nComp(), IntVect(0))) {
            } else {
                vel_time_mean[lev]->setVal(0.0);
                t_avg_count[lev] = 0.0;
            }
        }


        load_chkpt_field(background_state[lev],
                           MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "ReferenceProfile"),
                           lev, 0, 0, comp_count_base_read, base_state_grow,  true);

        if (comp_count_base_read < 4) {
            for (MFIter mfi(background_state[lev],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                Array4<Real> const& fab = background_state[lev].array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    fab(i,j,k,ReferenceProfile::base_theta_comp) = getRhoThetaFromPressure(fab(i,j,k,ReferenceProfile::pbase_comp))
                                                     / fab(i,j,k,ReferenceProfile::base_density_comp);
                });
            }
        }
        if (comp_count_base_read < 5) {
            for (MFIter mfi(background_state[lev],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                Array4<Real> const& fab = background_state[lev].array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    fab(i,j,k,ReferenceProfile::base_vapor_comp) = zero;
                });
            }
        }
        background_state[lev].FillBoundary(geom[lev].periodicity());

        if (SolverSettings::grid_kind != MeshType::UniformSpacing)  {
            IntVect ng = z_phys_nd[lev]->nGrowVect();
            atmsim_checkpoint::load_field_multifab(
                *z_phys_nd[lev], MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Z_Phys_nd"),
                0, 0, 1, ng,  true, atmsim_checkpoint::geom_periodicity(geom[lev]));
            refresh_terrain_fabs(lev);

            if (has_nest_base_state(lev)) {
                build_nested_reference_state(lev, background_state[lev]);
            }

        } else {
            refresh_zsfc_node(lev);

            if (has_nest_base_state(lev)) {
                build_nested_reference_state(lev, background_state[lev]);
            }
        }

        if (sbm_transport_obj) {
            AMREX_ALWAYS_ASSERT(sbm_transport_obj->is_defined(lev));
            AMREX_ALWAYS_ASSERT(jacobian_cc[lev] != nullptr);
            AMREX_ALWAYS_ASSERT(mapfac[lev][MapFactorField::m_x] != nullptr);
            AMREX_ALWAYS_ASSERT(mapfac[lev][MapFactorField::m_y] != nullptr);
            std::string diagnostic;
            if (!sbm_transport_obj->recompute_level_measure(
                    lev, *jacobian_cc[lev], *mapfac[lev][MapFactorField::m_x],
                    *mapfac[lev][MapFactorField::m_y], diagnostic)) {
                amrex::Abort("SBM M3 restart mapped measure: " + diagnostic);
            }
            if (!sbm_transport_obj->validate_terrain_mesh(lev, *z_phys_nd[lev], diagnostic)) {
                amrex::Abort(diagnostic);
            }
        }

        {
            Real min_vert_spacing_terrain = find_terrain_min_dz(*z_phys_nd[lev]);
            micro->Set_min_spacing(lev, min_vert_spacing_terrain);
        }

        std::vector<int> moist_restart_idx;
        std::vector<std::string> moist_names;
        micro->Get_MoistField_Restart_Vars(lev, solveConfig, moist_restart_idx, moist_names);
        int moist_restart_count = static_cast<int>(moist_restart_idx.size());
        const bool sdm = (solveConfig.moist_physics_kind == MoistureScheme::LagrangianDroplets);
        bool rainfall_accum_absent = false;
        for (int var = 0; var < moist_restart_count; var++) {
            const int ncomp  = 1;
            IntVect moist_ghosts = moist_mf_list[lev][moist_restart_idx[var]]->nGrowVect();
            const std::string moist_path =
                amrex::MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", moist_names[var]);
            if (sdm) {
                if (!load_chkpt_field_opt(*(moist_mf_list[lev][moist_restart_idx[var]]), moist_path,
                                                   lev, 0, 0, ncomp, moist_ghosts,  true)) {
                    Warning("Restart checkpoint " + restart_chkfile + " has no " + moist_names[var]
                            + " at level " + std::to_string(lev) + "; it starts from zero");
                }
            } else if (moist_names[var] == "PrecipAccum") {
                rainfall_accum_absent = !load_chkpt_field_opt(*(moist_mf_list[lev][moist_restart_idx[var]]),
                                                                      moist_path, lev, 0, 0, ncomp,
                                                                      moist_ghosts,  true);
            } else {
                load_chkpt_field(*(moist_mf_list[lev][moist_restart_idx[var]]), moist_path,
                                   lev, 0, 0, ncomp, moist_ghosts,  true);
            }
        }
        if (rainfall_accum_absent) {
            migrate_old_precip_totals(lev);
        }

        if(solveConfig.turbine_array_type == WindParkKind::DiskAreaTke or
           solveConfig.turbine_array_type == WindParkKind::EWP or
           solveConfig.turbine_array_type == WindParkKind::UniformDisk){
            IntVect ng = WindTurbineField[lev].nGrowVect();
            load_chkpt_field(WindTurbineField[lev],
                               amrex::MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "NumTurb"),
                               lev, 0, 0, 1, ng,  true);
        }

        if (solveConfig.land_model_type != LandModelScheme::None) {
            amrex::Print() << "Reading LSM variables" << std::endl;
            for (int ivar(0); ivar<land_store[lev].size(); ++ivar) {
                MultiFab& dst = *(land_store[lev][ivar]);
                const std::string land_file = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                    atmsim_checkpoint_lsm_data::lsm_entry_stem(landsurf_data_name, ivar));
                if (atmsim_checkpoint_lsm_data::is_optional_field(landsurf_data_name, ivar)) {
                    load_chkpt_field_opt(dst, land_file, lev, 0, 0, dst.nComp(),
                                                  dst.nGrowVect(),  true);
                } else {
                    load_chkpt_field(dst, land_file, lev, 0, 0, dst.nComp(),
                                       dst.nGrowVect(),  true);
                }
            }
            for (int flux_index(0); flux_index<land_flux[lev].size(); ++flux_index) {
                MultiFab& dst = *(land_flux[lev][flux_index]);
                load_chkpt_field(dst, MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "LsmFlux" + std::to_string(flux_index)),
                                   lev, 0, 0, dst.nComp(), dst.nGrowVect(),  true);
            }

            if (solveConfig.land_model_type == LandModelScheme::SLM) {
                const std::string rainfall_path =
                    MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "SlmPrecip");
                if (atmsim_checkpoint::path_present_on_io(rainfall_path + "_H")) {
                    load_chkpt_field(*surface_precip_mf[lev], rainfall_path, lev, 0, 0, surface_precip_mf[lev]->nComp(),
                                       surface_precip_mf[lev]->nGrowVect(),  true);
                } else {
                    amrex::Warning("Checkpoint has no SLM precipitation baseline; "
                                   "seeding it from the cumulative precipitation field");
                    surface_precip_mf[lev]->setVal(0.0);
                    const auto rainfall_sources = micro
                        ? micro->Get_SurfPrecipTallyPtrs(lev)
                        : SfcPrecipAccumFields{};
                    const bool prefer_total_source = sfc_precip_has_total_source(rainfall_sources);
                    for (MFIter mfi(*surface_precip_mf[lev], TileXYOnly()); mfi.isValid(); ++mfi) {
                        const Box& bx_horiz = mfi.tilebox();
                        auto rainfall_arr = surface_precip_mf[lev]->array(mfi);
                        const MultiFab* source = prefer_total_source ? rainfall_sources.total.accum
                                                           : rainfall_sources.rainfall_src.accum;
                        auto surface_src_view = source ? source->const_array(mfi) : Array4<const Real>{};
                        const Real factor = prefer_total_source ? rainfall_sources.total.scale_to_kg_m2
                                                      : rainfall_sources.rainfall_src.scale_to_kg_m2;
                        ParallelFor(bx_horiz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                        {
                            rainfall_arr(i,j,k) = surface_src_view ? surface_src_view(i,j,k) * factor : Real(0.0);
                        });
                    }
                }
            }

            lsm.RestoreSnapshot(lev, restart_chkfile);
        }

        if (land_relaxation_model.active()) {
            land_relaxation_model.restore_surface_fields(lev, restart_chkfile,
                                               atmsim_checkpoint::geom_periodicity(geom[lev]));
        }
        rrtmgp_lsm_obj.restore_surface_fields(lev, restart_chkfile,
                                    atmsim_checkpoint::geom_periodicity(geom[lev]));

        std::string RadiationHeatPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Qrad_H");
        if ((solveConfig.radiation_type != RadiationKind::None) && atmsim_checkpoint::path_present_on_io(RadiationHeatPath)) {
            amrex::Print() << "Reading radiativetransfer layer_heating_rate rates" << std::endl;
            int heating_comp_count = heat_rate_mf[lev]->nComp();
            load_chkpt_field(*heat_rate_mf[lev],
                               MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Qrad"),
                               lev, 0, 0, heating_comp_count, IntVect(0));
        }

        if (solveConfig.lagged_microphys_heating) {
            if (!load_chkpt_field_opt(*microphys_heating[lev],
                    MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "MPHeating"),
                    lev, 0, 0, 1, IntVect(0))) {
                amrex::Print() << "Checkpoint has no theta_delta_hist microphysical layer_heating_rate on level " << lev
                               << "; it starts from zero" << std::endl;
            }
        }

        if (shoc_level_drivers[lev]) {
            MultiFab shoc_retained(grids[lev],dmap[lev],ClosureDriver::RetainedSlotCount,0);
            if (load_chkpt_field_opt(shoc_retained,
                    MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "ShocCarried"),
                    lev, 0, 0, ClosureDriver::RetainedSlotCount, IntVect(0))) {
                shoc_level_drivers[lev]->write_retained_values(shoc_retained);
            }
        }

        IntVect ng = mapfac[lev][MapFactorField::m_x]->nGrowVect();
        std::string MapScaleMxPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "MapFactor_mx_H");
        load_chkpt_field(*mapfac[lev][MapFactorField::m_x],
                           MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                  atmsim_checkpoint::path_present_on_io(MapScaleMxPath) ? "MapFactor_mx" : "MapFactor_m"),
                           lev, 0, 0, 1, ng,  true);


        ng = mapfac[lev][MapFactorField::u_x]->nGrowVect();
        std::string MapScaleUxPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "MapFactor_ux_H");
        load_chkpt_field(*mapfac[lev][MapFactorField::u_x],
                           MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                  atmsim_checkpoint::path_present_on_io(MapScaleUxPath) ? "MapFactor_ux" : "MapFactor_u"),
                           lev, 0, 0, 1, ng,  true);


        ng = mapfac[lev][MapFactorField::v_x]->nGrowVect();
        std::string MapScaleVxPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "MapFactor_vx_H");
        load_chkpt_field(*mapfac[lev][MapFactorField::v_x],
                           MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                  atmsim_checkpoint::path_present_on_io(MapScaleVxPath) ? "MapFactor_vx" : "MapFactor_v"),
                           lev, 0, 0, 1, ng,  true);




        std::string LandMaskPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "LMASK_0_H");
        if (atmsim_checkpoint::path_present_on_io(LandMaskPath))
        {
            amrex::Print() << "Reading LMASK data" << std::endl;
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab landmask_at_time(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                load_chkpt_field(landmask_at_time,
                                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                          "LMASK_" + std::to_string(nt)),
                                   lev, 0, 0, 1, ng,  true);
                for (MFIter mfi(landmask_at_time); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.growntilebox();
                    Array4<int>  const& target_arr = land_flag_lev[lev][nt]->array(mfi);
                    Array4<Real> const& src_cell_view = landmask_at_time.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        target_arr(i,j,k) = int(src_cell_view(i,j,k));
                    });
                }
            }
        } else {
            land_flag_lev[lev][0]->setVal(solveConfig.on_land[lev]);
            land_flag_lev[lev][0]->FillBoundary(geom[lev].periodicity());
        }

        std::string UnderlyingLandMaskPath = MultiFabFileFullPrefix(
            lev, restart_chkfile, "Level_", "LMASK_UNDERLYING_0_H");
        if (atmsim_checkpoint::path_present_on_io(UnderlyingLandMaskPath))
        {
            amrex::Print() << "Reading underlying LMASK data" << std::endl;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab underlying_at_time(ba2d[lev], dmap[lev], 1, ng);
            load_chkpt_field(underlying_at_time,
                               MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                      "LMASK_UNDERLYING_0"),
                               lev, 0, 0, 1, ng,  true);
            base_lmask_lev[lev] = std::make_unique<iMultiFab>(ba2d[lev], dmap[lev], 1, ng);
            for (MFIter mfi(underlying_at_time); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.growntilebox();
                Array4<int>  const& target_arr = base_lmask_lev[lev]->array(mfi);
                Array4<Real> const& src_cell_view = underlying_at_time.array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    target_arr(i,j,k) = int(src_cell_view(i,j,k));
                });
            }
        } else if (solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
            atmsim_checkpoint_landmask::reinstate_coarse_obstacle_mask(*land_flag_lev[lev][0]);
            snapshot_underlying_mask(lev);
        }

        if (solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
            if (embedded_forcing_enabled(lev)) {
                sync_immersed_mask(lev);
            } else if (base_lmask_lev[lev]) {
                iMultiFab::Copy(*land_flag_lev[lev][0], *base_lmask_lev[lev],
                                0, 0, 1, land_flag_lev[lev][0]->nGrowVect());
                land_flag_lev[lev][0]->FillBoundary(geom[lev].periodicity());
            }
        }

        std::string FirstSeaTempPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "SST_0_H");
        if (atmsim_checkpoint::path_present_on_io(FirstSeaTempPath))
        {
            amrex::Print() << "Reading SST data" << std::endl;
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            sst_by_lev[lev][0] = std::make_unique<MultiFab>(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                load_chkpt_field(*sst_by_lev[lev][nt],
                                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                          "SST_" + std::to_string(nt)),
                                   lev, 0, 0, 1, ng,  true);
            }
        }

        std::string FirstSkinTempPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "TSK_0_H");
        if (atmsim_checkpoint::path_present_on_io(FirstSkinTempPath))
        {
            amrex::Print() << "Reading TSK data" << std::endl;
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            tsk_by_lev[lev][0] = std::make_unique<MultiFab>(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                load_chkpt_field(*tsk_by_lev[lev][nt],
                                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                          "TSK_" + std::to_string(nt)),
                                   lev, 0, 0, 1, ng,  true);
            }
        }

        if (surface_temperature_route.method !=
            atmsim_checkpoint_surface_temperature::GroundTempRemap::None) {
            migrate_old_surface_temp(lev, surface_temperature_route,
                                               surface_pressure_ready);
        }

        std::string LandTypePath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "LANDTYPE_0_H");
        if (atmsim_checkpoint::path_present_on_io(LandTypePath))
        {
            amrex::Print() << "Reading LANDTYPE data" << std::endl;
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab landtype_at_time(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                load_chkpt_field(landtype_at_time,
                                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                          "LANDTYPE_" + std::to_string(nt)),
                                   lev, 0, 0, 1, ng,  true);
                for (MFIter mfi(landtype_at_time); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.growntilebox();
                    Array4<int>  const& target_arr = vegetation_class_lev[lev][nt]->array(mfi);
                    Array4<Real> const& src_cell_view = landtype_at_time.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        target_arr(i,j,k) = int(src_cell_view(i,j,k));
                    });
                }
            }
        }

        std::string SoilTypePath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "SOILTYPE_0_H");
        if (atmsim_checkpoint::path_present_on_io(SoilTypePath))
        {
            amrex::Print() << "Reading SOILTYPE data" << std::endl;
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            MultiFab soiltype_at_time(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                load_chkpt_field(soiltype_at_time,
                                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                          "SOILTYPE_" + std::to_string(nt)),
                                   lev, 0, 0, 1, ng,  true);
                for (MFIter mfi(soiltype_at_time); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.growntilebox();
                    Array4<int>  const& target_arr = soil_class_lev[lev][nt]->array(mfi);
                    Array4<Real> const& src_cell_view = soiltype_at_time.array(mfi);
                    ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        target_arr(i,j,k) = int(src_cell_view(i,j,k));
                    });
                }
            }
        }

        std::string FirstUrbanFractionPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "URBAN_FRAC_0_H");
        if (atmsim_checkpoint::path_present_on_io(FirstUrbanFractionPath))
        {
            amrex::Print() << "Reading CityCanopy fraction" << std::endl;
            int ntimes = 1;
            ng = vars_next[lev][Vars::cons].nGrowVect(); ng[2]=0;
            urban_share_lev[lev][0] = std::make_unique<MultiFab>(ba2d[lev],dmap[lev],1,ng);
            for (int nt(0); nt<ntimes; ++nt) {
                load_chkpt_field(*urban_share_lev[lev][nt],
                                   MultiFabFileFullPrefix(lev, restart_chkfile, "Level_",
                                                          "URBAN_FRAC_" + std::to_string(nt)),
                                   lev, 0, 0, 1, ng,  true);
            }
        }

        IntVect ngv = vars_next[lev][Vars::cons].nGrowVect(); ngv[2] = 0;

        std::string LatitudePath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "LAT_H");
        if (atmsim_checkpoint::path_present_on_io(LatitudePath)) {
            amrex::Print() << "Reading Lat/Lon variables" << std::endl;
            north_mf[lev] = std::make_unique<MultiFab>(ba2d[lev],dmap[lev],1,ngv);
            lon_fields[lev] = std::make_unique<MultiFab>(ba2d[lev],dmap[lev],1,ngv);
            load_chkpt_field(*north_mf[lev], MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "LAT"),
                               lev, 0, 0, 1, ngv,  true);
            load_chkpt_field(*lon_fields[lev], MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "LON"),
                               lev, 0, 0, 1, ngv,  true);
        }

        std::string CoriolisPath = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "SinPhi_H");
        if (atmsim_checkpoint::path_present_on_io(CoriolisPath)) {
            amrex::Print() << "Reading Coriolis factors" << std::endl;
            sinLatMap_m[lev] = std::make_unique<MultiFab>(ba2d[lev],dmap[lev],1,ngv);
            latCosine_m[lev] = std::make_unique<MultiFab>(ba2d[lev],dmap[lev],1,ngv);
            load_chkpt_field(*sinLatMap_m[lev], MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "SinPhi"),
                               lev, 0, 0, 1, ngv,  true);
            load_chkpt_field(*latCosine_m[lev], MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "CosPhi"),
                               lev, 0, 0, 1, ngv,  true);
        }

    }

    {
        IntVect surface_ghosts = vars_next[0][Vars::cons].nGrowVect(); surface_ghosts[2] = 0;
        Vector<Periodicity> period(finest_level+1);
        for (int lev = 0; lev <= finest_level; ++lev) { period[lev] = geom[lev].periodicity(); }
        meso_surface_fields.restore_surface_fields(restart_chkfile, finest_level+1, ba2d, dmap,
                                           surface_ghosts, period, refRatio());
        bool any_surface_field = false;
        for (const auto& d : MesoSurfaceFields::catalog()) {
            any_surface_field = any_surface_field || (meso_surface_fields.get(0, d.id) != nullptr);
        }
        if (!any_surface_field && reads_meso_surface_fields() &&
            solveConfig.startup_mode == InitialSource::MESOInput) {
            Print() << "NOTE: the checkpoint holds no mesoinput land and soil field at level 0: "
                       "it was written without the evolve_temp two-stream balance, with a land "
                       "model, from a mesoinput file that gave none, or before these fields "
                       "were stored. None is restored, and the mesoinput file is not read again "
                       "on a restart.\n";
        }
    }

    const bool conformal_buildings = is_fitted_building_eb_postponed();
    if (solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            if (conformal_buildings) { build_fitted_obstacle_eb(lev); }
            build_immersed_obstacle_heights(lev);
            if (conformal_buildings) {
                make_terrain_masking(lev);
                flag_iface_mismatch(lev);
                if (embedded_forcing_enabled(lev)) { sync_immersed_mask(lev); }
            }
        }
    }

    if (pinned_dt_cfl_limit && pinned_dt[0] > zero &&
        atmsim_checkpoint::path_present_on_io(restart_chkfile + "/pinned_dt_cfl_limit")) {
        Vector<char> FixedStepBytes;
        ParallelDescriptor::ReadAndBcastFile(restart_chkfile + "/pinned_dt_cfl_limit", FixedStepBytes);
        std::istringstream fixed_step_in(std::string(FixedStepBytes.dataPtr()), std::istringstream::in);
        double stored_cfl = -1.0;
        int saved_nlevs = 0;
        fixed_step_in >> stored_cfl >> saved_nlevs;
        bool inputs_match = (saved_nlevs == max_level+1);
        Vector<double> stored_dt(max_level+1), stored_fast_dt(max_level+1);
        for (int lev = 0; inputs_match && lev <= max_level; ++lev) {
            double input_dt = 0.0, input_fast_dt = 0.0;
            fixed_step_in >> input_dt >> input_fast_dt >> stored_dt[lev] >> stored_fast_dt[lev];
            inputs_match = !fixed_step_in.fail() && input_dt == pinned_dt[lev] && input_fast_dt == pinned_fast_dt[lev] &&
                          stored_dt[lev] > 0.0 && stored_dt[lev] <= pinned_dt[lev];
        }
        if (inputs_match) {
            if (stored_dt[0] < pinned_dt[0]) {
                pinned_dt      = stored_dt;
                pinned_fast_dt = stored_fast_dt;
                Print() << "Restored the fixed dt lowered to the CFL limit from the checkpoint: "
                        << pinned_dt[0] << " at level 0" << std::endl;
            }
            if (stored_cfl == static_cast<double>(cfl)) {
                pinned_dt_check_grids.resize(finest_level+1);
                for (int lev = 0; lev <= finest_level; ++lev) {
                    pinned_dt_check_grids[lev] = grids[lev];
                }
            } else {
                Print() << "sim.cfl = " << cfl << " differs from the " << stored_cfl
                        << " of the checkpoint; checking the fixed dt against it again" << std::endl;
            }
        }
    }

    if (solveConfig.auto_raise_offcenter &&
        atmsim_checkpoint::path_present_on_io(restart_chkfile + "/raised_beta_s")) {
        Vector<char> RaisedBetaBytes;
        ParallelDescriptor::ReadAndBcastFile(restart_chkfile + "/raised_beta_s", RaisedBetaBytes);
        std::istringstream raised_beta_in(std::string(RaisedBetaBytes.dataPtr()), std::istringstream::in);
        double stored_input_value = 0.0, stored_lambda = 0.0, stored_raised_value = 0.0;
        raised_beta_in >> stored_input_value >> stored_lambda >> stored_raised_value;
        if (!raised_beta_in.fail() &&
            stored_input_value == static_cast<double>(solveConfig.acoustic_offcenter_input) &&
            stored_lambda       == static_cast<double>(solveConfig.acoustic_offcenter_margin) &&
            stored_raised_value > static_cast<double>(solveConfig.acoustic_offcenter)) {
            solveConfig.acoustic_offcenter = static_cast<Real>(stored_raised_value);
            Print() << "Restored sim.acoustic_offcenter raised to the stability limit from the checkpoint: "
                    << solveConfig.acoustic_offcenter << std::endl;
        }
    }

    if (solveConfig.auto_raise_offcenter &&
        atmsim_checkpoint::path_present_on_io(restart_chkfile + "/variable_beta_s")) {
        Print() << "WARNING: the checkpoint turned on sim.use_variable_offcenter during the run; this is "
                << "no longer restored, and sim.acoustic_offcenter is raised to the stability limit of the terrain "
                << "instead. Set sim.use_variable_offcenter = true to keep the variable acoustic_offcenter" << std::endl;
    }

    if (solveConfig.land_model_type == LandModelScheme::MULTIPHYS) {
        std::string LandStepPath(restart_chkfile + "/lsm_step");
        if (atmsim_checkpoint::path_present_on_io(LandStepPath)) {
            Vector<char> LandStepBytes;
            ParallelDescriptor::ReadAndBcastFile(LandStepPath, LandStepBytes);
            std::string LandStepText(LandStepBytes.dataPtr());
            std::istringstream land_step_in(LandStepText, std::istringstream::in);
            int stored_step = 0;
            for (int lev = 0; lev <= finest_level; ++lev) {
                if (land_step_in >> stored_step) {
                    lsm.Set_Land_Step(lev, stored_step);
                    if (lsm.uses_private_ground_driver(lev)) {
                        Print() << "Restored LSM step counter at level " << lev
                                << " to " << stored_step << std::endl;
                    }
                }
            }
        } else {
            Print() << "Warning: legacy checkpoint without lsm_step file; "
                    << "LSM substep schedule will reset (may break bitwise reproducibility)."
                    << std::endl;
        }

        if (solveConfig.land_model_type == LandModelScheme::MULTIPHYS) {
            const std::string LandRestartDir(restart_chkfile + "/landmodel_restart");
            const std::string RestartIndexPath(LandRestartDir + "/Manifest");

            int restart_status = 0;
            std::string check_error;
            Vector<Vector<int>> matched_slots(finest_level + 1);
            Vector<Vector<std::string>> matched_files(finest_level + 1);
            Vector<int> used_prestamp_crop(finest_level + 1, 0);

            if (ParallelDescriptor::IOProcessor()) {
                const bool dir_present = amrex::FileSystem::Exists(LandRestartDir);
                const bool index_present = dir_present && amrex::FileExists(RestartIndexPath);

                if (!dir_present) {
                    restart_status = 0;
                } else if (index_present) {
                    restart_status = 1;
                    std::ifstream min(RestartIndexPath);
                    std::string manifest_contents((std::istreambuf_iterator<char>(min)),
                                      std::istreambuf_iterator<char>());
                    std::vector<atmsim_meso_nest::LandRestartEntry> index_entries;
                    if (!atmsim_meso_nest::parse_restart_index(manifest_contents, index_entries, check_error)) {
                        restart_status = -1;
                    } else {
                        for (const auto& me : index_entries) {
                            if (me.level < 0 || me.level > finest_level || !lsm.uses_private_ground_driver(me.level)) {
                                check_error = "LSM-MP restart manifest contains entry '" + me.file +
                                                   "' for level " + std::to_string(me.level) +
                                                   ", which does not run its own LSM-MP driver in this restart.";
                                restart_status = -1;
                                break;
                            }
                        }
                    }

                    if (restart_status == 1) {
                        for (int lev = 0; lev <= finest_level; ++lev) {
                            if (!lsm.uses_private_ground_driver(lev)) { continue; }
                            const auto expected = lsm.Get_Land_Restart_Records(lev);
                            std::vector<int> slot_ids;
                            std::vector<std::string> file_names;
                            std::vector<bool> full_footprint_flags;
                            if (!atmsim_meso_nest::match_restart_level(
                                    lev, expected, index_entries, slot_ids, file_names,
                                    check_error, &full_footprint_flags)) {
                                restart_status = -1;
                                break;
                            }

                            std::string missing_list;
                            for (std::size_t n = 0; n < file_names.size(); ++n) {
                                const std::string candidate_path = LandRestartDir + "/" + file_names[n];
                                if (!amrex::FileExists(candidate_path)) {
                                    if (!missing_list.empty()) { missing_list += ", "; }
                                    missing_list += candidate_path;
                                }
                            }
                            if (!missing_list.empty()) {
                                check_error = "Incomplete MultiPhys restart checkpoint at level " +
                                                   std::to_string(lev) + ": missing " + missing_list;
                                restart_status = -1;
                                break;
                            }


                            matched_slots[lev].assign(slot_ids.begin(), slot_ids.end());
                            matched_files[lev].assign(file_names.begin(), file_names.end());
                        }
                    }
                } else {
                    restart_status = 2;
                    for (int lev = 0; lev <= finest_level; ++lev) {
                        if (!lsm.uses_private_ground_driver(lev)) { continue; }
                        const auto expected = lsm.Get_Land_Restart_Records(lev);
                        if (expected.size() > 1) {
                            std::string missing_list;
                            int found = 0;
                            for (std::size_t n = 0; n < expected.size(); ++n) {
                                const std::string f = LandRestartDir + "/Level_" + std::to_string(lev) +
                                                      "_" + std::to_string(n) + ".nc";
                                if (amrex::FileExists(f)) {
                                    ++found;
                                } else {
                                    if (!missing_list.empty()) { missing_list += ", "; }
                                    missing_list += f;
                                }
                            }
                            if (found < static_cast<int>(expected.size())) {
                                check_error = "Incomplete MultiPhys multi-nest restart checkpoint at level " +
                                                   std::to_string(lev) + ": missing " + missing_list +
                                                   " (and no landmodel_restart/Manifest is present).";
                            } else {
                                check_error = "Legacy positional MultiPhys multi-nest checkpoint at level " +
                                                   std::to_string(lev) + " lacks '" + RestartIndexPath +
                                                   "' and cannot safely verify sibling nest identity or file "
                                                   "ordering. Regenerate the checkpoint with the current ATMSIM version.";
                            }
                            restart_status = -1;
                            break;
                        }

                        const std::string level_file = LandRestartDir + "/Level_" + std::to_string(lev) + ".nc";
                        if (!amrex::FileExists(level_file)) {
                            check_error = "Incomplete MultiPhys restart checkpoint: '" + LandRestartDir +
                                               "' exists, but active driver-owned level " + std::to_string(lev) +
                                               " is missing '" + level_file + "'.";
                            restart_status = -1;
                            break;
                        }
                        matched_slots[lev] = {-1};
                        matched_files[lev] = {"Level_" + std::to_string(lev) + ".nc"};
                    }
                }
            }

            ParallelDescriptor::Bcast(&restart_status, 1, ParallelDescriptor::IOProcessorNumber());
            if (restart_status < 0) {
                int error_length = static_cast<int>(check_error.size());
                ParallelDescriptor::Bcast(&error_length, 1, ParallelDescriptor::IOProcessorNumber());
                if (!ParallelDescriptor::IOProcessor()) {
                    check_error.resize(static_cast<std::size_t>(error_length));
                }
                if (error_length > 0) {
                    ParallelDescriptor::Bcast(check_error.data(), error_length,
                                              ParallelDescriptor::IOProcessorNumber());
                }
                amrex::Abort(check_error);
            }

            if (restart_status == 0) {
                Print() << "WARNING: Legacy checkpoint " << restart_chkfile
                        << " has no landmodel_restart directory; MultiPhys will low_t_flag-initialize "
                           "from land setup files on all driver-owned levels." << std::endl;
            } else {
                for (int lev = 0; lev <= finest_level; ++lev) {
                    if (!lsm.uses_private_ground_driver(lev)) { continue; }
                    int slot_count = static_cast<int>(matched_slots[lev].size());
                    ParallelDescriptor::Bcast(&slot_count, 1, ParallelDescriptor::IOProcessorNumber());
                    if (!ParallelDescriptor::IOProcessor()) {
                        matched_slots[lev].resize(static_cast<std::size_t>(slot_count));
                    }
                    if (slot_count > 0) {
                        ParallelDescriptor::Bcast(matched_slots[lev].data(), slot_count,
                                                  ParallelDescriptor::IOProcessorNumber());
                    }

                    lsm.Read_Land_Restart(lev, LandRestartDir, matched_slots[lev]);

                    if (ParallelDescriptor::IOProcessor()) {
                        if (matched_files[lev].size() > 1) {
                            std::ostringstream sibling_file_text;
                            for (int k = 0; k < static_cast<int>(matched_files[lev].size()); ++k) {
                                if (k > 0) { sibling_file_text << ", "; }
                                sibling_file_text << matched_files[lev][k];
                            }
                            Print() << "Restored full MultiPhys evolve_temp state from "
                                    << matched_files[lev].size() << " sibling nest files ("
                                    << sibling_file_text.str() << ") by nest identity"
                                    << (used_prestamp_crop[lev] ? " (legacy pre-stamp V1 full-footprint manifest)" : "")
                                    << " at level " << lev << std::endl;
                        } else if (matched_files[lev].size() == 1) {
                            Print() << "Restored full MultiPhys evolve_temp state from "
                                    << LandRestartDir << "/" << matched_files[lev][0]
                                    << (restart_status == 2 ? " (legacy single-nest checkpoint)" : "")
                                    << (used_prestamp_crop[lev] ? " (legacy pre-stamp V1 full-footprint manifest)" : "")
                                    << " at level " << lev << std::endl;
                        }
                    }
                }
            }
        }
    }

    reloadTracers((ParGDBBase*)GetParGDB(),restart_chkfile);
    if (Microphysics::moistureModelClass(solveConfig.moist_physics_kind) == MicroFrameType::Lagrangian) {
        dynamic_cast<ParticleMicrophysics&>(*micro).reloadParticles((ParGDBBase*)GetParGDB(),restart_chkfile);
    }


}

void
ATMSIM::LoadVelocityOnlyRestart (int target_fill_index, std::string& vel_source_path)
{
    Print() << "Reading vels only from native checkpoint " << vel_source_path << " at level " << target_fill_index << "\n";

    AMREX_ALWAYS_ASSERT(target_fill_index >= 0 && target_fill_index <= finest_level);

    int lev = target_fill_index;

    const int vel_var_ids[3] = {Vars::xvel, Vars::yvel, Vars::zvel};
    const char* face_label[3] = {"XFace", "YFace", "ZFace"};
    for (int idir = 0; idir < 3; ++idir) {
        const std::string mf_name = MultiFabFileFullPrefix(lev, vel_source_path, "Level_", face_label[idir]);
        if (!atmsim_checkpoint::path_present_on_io(mf_name + "_H")) {
            Abort("sim.velocity_checkpoint_path: " + mf_name + "_H not found; does " + vel_source_path +
                  " have level " + std::to_string(lev) + "?");
        }

        MultiFab vel;
        VisMF::Read(vel, mf_name);

        MultiFab& dst = vars_next[lev][vel_var_ids[idir]];
        if (!vel.boxArray().contains(dst.boxArray())) {
            Abort("sim.velocity_checkpoint_path: the level " + std::to_string(lev) + " grids in " +
                  vel_source_path + " do not cover the level " + std::to_string(lev) + " grids of this run");
        }
        dst.ParallelCopy(vel,0,0,1,IntVect(0),IntVect(0));
        dst.setBndry(sentinel_large_value);
    }
}

void
ATMSIM::LoadSurfaceLayerRestart ()
{
    int n_sfc_faces = 0;
    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
        if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
            n_sfc_faces += 1;
        }
    }

    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        if (m_SurfaceLayer[ori])  {
            std::string face = "_" + std::to_string(ori);
            if (n_sfc_faces == 1 && static_cast<int>(ori) == Orientation::zlo()) {
                face = "";
            }

            const bool similarity_time_avg = m_SurfaceLayer[ori]->mean_field_is_time_averaged();
            Vector<int>          similarity_avg_init;
            Vector<Vector<Real>> similarity_plane_avg;
            if (similarity_time_avg) {
                const std::string SimilarityAvgStream(restart_chkfile + "/most_time_average" + face);
                if (atmsim_checkpoint::path_present_on_io(SimilarityAvgStream)) {
                    Vector<char> fileCharPtr;
                    ParallelDescriptor::ReadAndBcastFile(SimilarityAvgStream, fileCharPtr);
                    std::string fileCharPtrString(fileCharPtr.dataPtr());
                    std::istringstream ism(fileCharPtrString, std::istringstream::in);

                    int stored_avg_count = 0;
                    ism >> stored_avg_count;
                    if (stored_avg_count == m_SurfaceLayer[ori]->get_num_mean_fields()) {
                        for (int lev = 0; lev <= finest_level; ++lev) {
                            int init_flag = 0, n_avg_values = 0;
                            if (!(ism >> init_flag >> n_avg_values)) { break; }
                            Vector<Real> plane_mean_vals(n_avg_values);
                            bool line_complete = true;
                            for (int mean_idx(0); mean_idx < n_avg_values; ++mean_idx) {
                                if (!(ism >> plane_mean_vals[mean_idx])) { line_complete = false; break; }
                            }
                            if (!line_complete) { break; }
                            similarity_avg_init.push_back(init_flag);
                            similarity_plane_avg.push_back(plane_mean_vals);
                        }
                    } else {
                        amrex::Print() << "NOTE: checkpoint holds " << stored_avg_count << " surface-layer "
                                          "averages but this run expects "
                                       << m_SurfaceLayer[ori]->get_num_mean_fields()
                                       << "; the time filter will start over" << std::endl;
                    }
                } else {
                    amrex::Print() << "NOTE: this checkpoint does not carry the surface-layer time "
                                      "filter state; the filtered averages will start over"
                                   << std::endl;
                }
            }

            for (int lev = 0; lev <= finest_level; ++lev)
            {
                amrex::Print() << "Reading SIMILARITY variables for face " << ori << std::endl;

                auto read_similarity_var = [&] (const std::string& name, MultiFab* dst) {
                    const std::string mf_name = MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", name);
                    if (atmsim_checkpoint::path_present_on_io(mf_name + "_H")) {
                        MultiFab read_buffer;
                        VisMF::Read(read_buffer, mf_name);
                        IntVect ng = amrex::min(read_buffer.nGrowVect(), dst->nGrowVect());
                        dst->ParallelCopy(read_buffer, 0, 0, 1, ng, ng, geom[lev].periodicity());
                        dst->ParallelCopy(read_buffer, 0, 0, 1, IntVect(0), ng, geom[lev].periodicity());
                        return true;
                    }
                    return false;
                };

                read_similarity_var("Ustar" + face, m_SurfaceLayer[ori]->get_u_scale(lev));

                read_similarity_var("Wstar" + face, m_SurfaceLayer[ori]->get_w_scale(lev));

                read_similarity_var("Tstar" + face, m_SurfaceLayer[ori]->get_t_scale(lev));

                read_similarity_var("Qstar" + face, m_SurfaceLayer[ori]->get_q_scale(lev));

                read_similarity_var("MoLen" + face, m_SurfaceLayer[ori]->get_mo_len(lev));

                read_similarity_var("Tsurf" + face, m_SurfaceLayer[ori]->get_surf_theta(lev));

                read_similarity_var("Qsurf" + face, m_SurfaceLayer[ori]->get_surf_q(lev));

                read_similarity_var("BL_HEIGHT" + face, m_SurfaceLayer[ori]->find_pbl_depth(lev));

                read_similarity_var("Z0" + face, m_SurfaceLayer[ori]->get_rough(lev));
                if (solveConfig.terrain_mode == TerrainKind::EB) {
                    MultiFab& z0 = *m_SurfaceLayer[ori]->get_rough(lev);
                    for (MFIter mfi(z0); mfi.isValid(); ++mfi) {
                        const int klo = mfi.validbox().smallEnd(2);
                        const int khi = mfi.validbox().bigEnd(2);
                        const auto a = z0.array(mfi);
                        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                            if (k < klo || k > khi) {
                                a(i,j,k) = a(i,j,amrex::Clamp(k,klo,khi));
                            }
                        });
                    }
                }

                m_SurfaceLayer[ori]->set_immersed_face_params(lev);

                if (similarity_time_avg && (lev < static_cast<int>(similarity_avg_init.size())) && similarity_avg_init[lev]) {
                    bool fully_restored = m_SurfaceLayer[ori]->set_mean_plane(lev, similarity_plane_avg[lev]);
                    for (int mean_idx(0); mean_idx < m_SurfaceLayer[ori]->get_num_mean_fields(); ++mean_idx) {
                        fully_restored = read_similarity_var("MOSTAvg" + std::to_string(mean_idx) + face,
                                                     m_SurfaceLayer[ori]->get_mean_field_ptr(lev,mean_idx)) && fully_restored;
                    }
                    if (fully_restored) {
                        m_SurfaceLayer[ori]->set_mean_field_initialized(lev);
                    } else {
                        amrex::Print() << "NOTE: the surface-layer time filter state at level " << lev
                                       << " is incomplete in this checkpoint; the filtered averages "
                                          "will start over" << std::endl;
                    }
                }
            }
        }
    }
}
