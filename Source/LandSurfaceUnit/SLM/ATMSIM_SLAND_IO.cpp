#include "ATMSIM_SLAND.H"

#include <AMReX_PlotFileUtil.H>
#include "AtmSim_NCIface.H"
#include "ATMSIM_RestartFieldLoader.H"

using namespace amrex;



void
SLM::GotoNextLine (std::istream& is)
{
    constexpr std::streamsize bl_ignore_max { 100000 };
    is.ignore(bl_ignore_max, '\n');
}

void SLM::SaveSnapshot (const int &lev, const std::string &checkpointname) const
{
    auto io_start_time = amrex::second();

    if (ParallelDescriptor::IOProcessor()) {

        amrex::Print() << " Writing SLM checkpoint at level " << lev << std::endl;

        std::string HeaderFileName(checkpointname + "/Level_" + std::to_string(lev) + "/SLM_Header");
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

        HeaderFile << "Checkpoint file for SLM\n";

        HeaderFile << m_soil_layer_count << "\n";

        for (int i = 0; i < static_cast<int>(m_landsurf_soil_dz.size()); ++i) {
            HeaderFile << m_landsurf_soil_dz[i] << " ";
        }
        HeaderFile << "\n";
        HeaderFile << "\n";

        HeaderFile << m_time_step << "\n";
        HeaderFile << time << "\n";
        HeaderFile << start_time << "\n";
        HeaderFile << m_calendar_day << "\n";
        HeaderFile << m_orbit_year << "\n";
        HeaderFile << m_orbit_month << "\n";
        HeaderFile << m_orbit_day << "\n";
        HeaderFile << m_orbit_second << "\n";
        HeaderFile << "\n";

        HeaderFile << abs_temp_shift << "\n";
        HeaderFile << t00 << "\n";
        HeaderFile << LEAF_AREA_INIT << "\n";
        HeaderFile << soil_nudge_time << "\n";
        HeaderFile << ref_height << "\n";
        HeaderFile << soil_roughness_length << "\n";
        HeaderFile << water_sat_max_init << "\n";
        HeaderFile << max_canopy_resist << "\n";
        HeaderFile << optimal_temp << "\n";
        HeaderFile << "\n";

        HeaderFile << soil_temp_nudging << "\n";
        HeaderFile << soil_moist_nudging << "\n";
        HeaderFile << 0 << "\n";
        HeaderFile << load_param_file << "\n";
        HeaderFile << lai_interp_enabled << "\n";
        HeaderFile << use_meso_lai << "\n";
        HeaderFile << use_mesoinput << "\n";
        HeaderFile << "\n";

        lsm_boxes_2d.writeOn(HeaderFile);
        HeaderFile << '\n';

        HeaderFile << is_first_step << " " << mesoinput_initialized << "\n";
    }

    amrex::ParallelDescriptor::Barrier();

    const std::string prefix = "SLM_";

    const DistributionMapping& dm = lsm_var_fields[0]->DistributionMap();
    IntVect ng = IntVect(0,0,0);
    {
        MultiFab landmask_mf = amrex::ToMultiFab(is_land_field);
        VisMF::Write(landmask_mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "is_land_field"));

        MultiFab landtype_mf = amrex::ToMultiFab(land_category);
        VisMF::Write(landtype_mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "land_category"));

        MultiFab vegetype_mf = amrex::ToMultiFab(veg_category);
        VisMF::Write(vegetype_mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "veg_category"));
    }

    {
        MultiFab mf(soil_temp_vars.boxArray(),dm,SLAND_DST::VarCount,0);
        MultiFab::Copy(mf,soil_temp_vars,0,0,SLAND_DST::VarCount,ng);
        VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "DST"));
    }

    {
        MultiFab mf(soil_moist_vars.boxArray(),dm,SLAND_DSW::VarCount,0);
        MultiFab::Copy(mf,soil_moist_vars,0,0,SLAND_DSW::VarCount,ng);
        VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "DSW"));
    }

    {
        MultiFab mf(net_radiation_field.boxArray(),dm,SLAND_NetRad::VarCount,0);
        MultiFab::Copy(mf,net_radiation_field,0,0,SLAND_NetRad::VarCount,ng);
        VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "net_radiation_field"));
    }

    {
        MultiFab mf(sland_diag.boxArray(),dm,SLAND_Diag::VarCount,0);
        MultiFab::Copy(mf,sland_diag,0,0,SLAND_Diag::VarCount,ng);
        VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "sland_diag"));
    }

    MultiFab mf(lsm_boxes_2d,dm,1,ng);

    MultiFab::Copy(mf,LAI,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "LAI"));

    MultiFab::Copy(mf,SAI,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "SAI"));

    MultiFab::Copy(mf,surface_temp_field,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "surface_temp_field"));

    MultiFab::Copy(mf,canop_temp_mf,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "canop_temp_mf"));

    MultiFab::Copy(mf,mw,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "mw"));

    MultiFab::Copy(mf,mws,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "mws"));

    MultiFab::Copy(mf,t_skin_mf,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "t_skin_mf"));

    MultiFab::Copy(mf,ground_skin_temp,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "ground_skin_temp"));

    MultiFab::Copy(mf,canopy_air_temp,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "canopy_air_temp"));

    MultiFab::Copy(mf,canopy_air_q,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "canopy_air_q"));

    MultiFab::Copy(mf,veg_present,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "veg_present"));

    MultiFab::Copy(mf,veg_heat_capacity,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "veg_heat_capacity"));

    MultiFab::Copy(mf,roughlen_surf,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "roughlen_surf"));

    MultiFab::Copy(mf,mix_length_sfc,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "mix_length_sfc"));

    MultiFab::Copy(mf,specific_1,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "specific_1"));

    MultiFab::Copy(mf,specific_2,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "specific_2"));

    MultiFab::Copy(mf,veg_emissivity_lw,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "veg_emissivity_lw"));

    MultiFab::Copy(mf,soil_emissivity_lw,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "soil_emissivity_lw"));

    MultiFab::Copy(mf,ztop_val,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "ztop_val"));

    MultiFab::Copy(mf,displacement_height,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "displacement_height"));

    MultiFab::Copy(mf,Rgl,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "Rgl"));

    MultiFab::Copy(mf,min_canopy_resist,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "min_canopy_resist"));

    MultiFab::Copy(mf,rc_scale_field,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "rc_scale_field"));

    MultiFab::Copy(mf,precip_extinction,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "precip_extinction"));

    MultiFab::Copy(mf,water_mass_max,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "water_mass_max"));

    MultiFab::Copy(mf,water_sat_max,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "water_sat_max"));

    MultiFab::Copy(mf,water_mass_inc,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "water_mass_inc"));

    MultiFab::Copy(mf,evap_dry,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "evap_dry"));

    MultiFab::Copy(mf,sensible_flux_canopy,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "sensible_flux_canopy"));

    MultiFab::Copy(mf,sensible_flux_soil,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "sensible_flux_soil"));

    MultiFab::Copy(mf,sensible_flux_air,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "sensible_flux_air"));

    MultiFab::Copy(mf,latent_flux_canopy,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "latent_flux_canopy"));

    MultiFab::Copy(mf,latent_flux_soil,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "latent_flux_soil"));

    MultiFab::Copy(mf,latent_flux_air,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "latent_flux_air"));

    MultiFab::Copy(mf,r_a,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "r_a"));

    MultiFab::Copy(mf,r_b,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "r_b"));

    MultiFab::Copy(mf,r_c,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "r_c"));

    MultiFab::Copy(mf,r_d,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "r_d"));

    MultiFab::Copy(mf,soil_evap_res,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "soil_evap_res"));

    MultiFab::Copy(mf,canop_wet_frac,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "canop_wet_frac"));

    MultiFab::Copy(mf,ref_height_field,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "ref_height_field"));

    MultiFab::Copy(mf,prev_albedo_field,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "prev_albedo_field"));

    MultiFab::Copy(mf,snow_age_tau_field,0,0,1,ng);
    VisMF::Write(mf, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "snow_age_tau_field"));

    for (int i = 0; i < static_cast<int>(unmapped_field_list.size()); i++) {
        MultiFab unmapped_field_copy(lsm_var_fields[unmapped_field_list[i]]->boxArray(),dm,1,IntVect(1,1,1));
        MultiFab::Copy(unmapped_field_copy,*(lsm_var_fields[unmapped_field_list[i]]),0,0,1,IntVect(1,1,1));
        VisMF::Write(unmapped_field_copy, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "Data" + std::to_string(unmapped_field_list[i])));
    }

    auto io_elapsed_time = amrex::second() - io_start_time;
    ParallelDescriptor::ReduceRealMax(io_elapsed_time,ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "    SLM Checkpoint write time = " << io_elapsed_time << " seconds." << '\n';
}

void SLM::RestoreSnapshot (const int &lev, const std::string &checkpointname)
{
    auto io_start_time = amrex::second();


    amrex::Print() << " Reading SLM checkpoint at level " << lev << std::endl;

    std::string File(checkpointname + "/Level_" + std::to_string(lev) + "/SLM_Header");

    VisMF::IO_Buffer io_buffer(VisMF::GetIOBufferSize());

    Vector<char> fileCharPtr;
    ParallelDescriptor::ReadAndBcastFile(File, fileCharPtr);
    std::string fileCharPtrString(fileCharPtr.dataPtr());
    std::istringstream is(fileCharPtrString, std::istringstream::in);

    std::string line, word;

    if (!std::getline(is, line) || line != "Checkpoint file for SLM") {
        amrex::Abort("SLM::RestoreSnapshot: " + File + " is not an SLM checkpoint header");
    }

    int saved_soil_layer_count = 0;
    if (!(is >> saved_soil_layer_count)) {
        amrex::Abort("SLM::RestoreSnapshot: cannot read the number of soil layers from " + File);
    }
    GotoNextLine(is);

    Vector<Real> saved_soil_dz;
    std::getline(is, line);
    {
        std::istringstream lis(line);
        while (lis >> word) {
            saved_soil_dz.push_back(static_cast<Real>(std::stod(word)));
        }
    }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        saved_soil_layer_count == m_soil_layer_count && static_cast<int>(saved_soil_dz.size()) == m_soil_layer_count,
        "SLM::RestoreSnapshot: the checkpoint's number of soil layers differs from slm.soil_layer_total");
    for (int k = 0; k < m_soil_layer_count; ++k) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::abs(saved_soil_dz[k] - m_landsurf_soil_dz[k]) <= Real(1.e-6) * m_landsurf_soil_dz[k],
            "SLM::RestoreSnapshot: the checkpoint's soil layer thicknesses differ from slm.soil_dz");
    }

    is >> m_time_step;
    is >> time;
    is >> start_time;
    is >> m_calendar_day;
    is >> m_orbit_year;
    is >> m_orbit_month;
    is >> m_orbit_day;
    is >> m_orbit_second;
    GotoNextLine(is);

    is >> abs_temp_shift;
    is >> t00;
    is >> LEAF_AREA_INIT;
    is >> soil_nudge_time;
    is >> ref_height;
    is >> soil_roughness_length;
    is >> water_sat_max_init;
    is >> max_canopy_resist;
    is >> optimal_temp;
    GotoNextLine(is);

    int reserved_sland_flag = 0;
    is >> soil_temp_nudging;
    is >> soil_moist_nudging;
    is >> reserved_sland_flag;
    is >> load_param_file;
    is >> lai_interp_enabled;
    is >> use_meso_lai;
    is >> use_mesoinput;
    amrex::ignore_unused(reserved_sland_flag);
    GotoNextLine(is);

    BoxArray ba;
    ba.readFrom(is);
    GotoNextLine(is);

    amrex::ignore_unused(ba);

    int saved_first_step = 0;
    int saved_mesoinput_initialized = (use_mesoinput) ? 1 : 0;
    {
        int a, b;
        if (is >> a >> b) { saved_first_step = a; saved_mesoinput_initialized = b; }
    }

    const std::string prefix = "SLM_";

    const Periodicity period = atmsim_checkpoint::geom_periodicity(m_geom);
    auto read_field = [&] (MultiFab& dst, const std::string& name, int ncomp,
                           const IntVect& ghost_read, bool src_ghost_flag)
    {
        atmsim_checkpoint::load_field_multifab(
            dst, MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + name),
            0, 0, ncomp, ghost_read, src_ghost_flag, period);
    };

    const DistributionMapping& dm = lsm_var_fields[0]->DistributionMap();
    atmsim_checkpoint::load_checkpoint_imultifab(is_land_field, lsm_boxes_2d, dm,
        MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "is_land_field"), period);
    atmsim_checkpoint::load_checkpoint_imultifab(land_category, lsm_boxes_2d, dm,
        MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "land_category"), period);
    atmsim_checkpoint::load_checkpoint_imultifab(veg_category, lsm_boxes_2d, dm,
        MultiFabFileFullPrefix(lev, checkpointname, "Level_", prefix + "veg_category"), period);

    read_field(soil_temp_vars, "DST", SLAND_DST::VarCount, IntVect(0), false);

    read_field(soil_moist_vars, "DSW", SLAND_DSW::VarCount, IntVect(0), false);

    read_field(net_radiation_field, "net_radiation_field", SLAND_NetRad::VarCount, IntVect(0), false);

    read_field(sland_diag, "sland_diag", SLAND_Diag::VarCount, IntVect(0), false);

    read_field(LAI, "LAI", 1, IntVect(0), false);

    read_field(SAI, "SAI", 1, IntVect(0), false);

    read_field(surface_temp_field, "surface_temp_field", 1, IntVect(0), false);

    read_field(canop_temp_mf, "canop_temp_mf", 1, IntVect(0), false);

    read_field(mw, "mw", 1, IntVect(0), false);

    read_field(mws, "mws", 1, IntVect(0), false);

    read_field(t_skin_mf, "t_skin_mf", 1, IntVect(0), false);

    read_field(ground_skin_temp, "ground_skin_temp", 1, IntVect(0), false);

    read_field(canopy_air_temp, "canopy_air_temp", 1, IntVect(0), false);

    read_field(canopy_air_q, "canopy_air_q", 1, IntVect(0), false);

    read_field(veg_present, "veg_present", 1, IntVect(0), false);

    read_field(veg_heat_capacity, "veg_heat_capacity", 1, IntVect(0), false);

    read_field(roughlen_surf, "roughlen_surf", 1, IntVect(0), false);

    read_field(mix_length_sfc, "mix_length_sfc", 1, IntVect(0), false);

    read_field(specific_1, "specific_1", 1, IntVect(0), false);

    read_field(specific_2, "specific_2", 1, IntVect(0), false);

    read_field(veg_emissivity_lw, "veg_emissivity_lw", 1, IntVect(0), false);

    read_field(soil_emissivity_lw, "soil_emissivity_lw", 1, IntVect(0), false);

    read_field(ztop_val, "ztop_val", 1, IntVect(0), false);

    read_field(displacement_height, "displacement_height", 1, IntVect(0), false);

    read_field(Rgl, "Rgl", 1, IntVect(0), false);

    read_field(min_canopy_resist, "min_canopy_resist", 1, IntVect(0), false);

    read_field(rc_scale_field, "rc_scale_field", 1, IntVect(0), false);

    read_field(precip_extinction, "precip_extinction", 1, IntVect(0), false);

    read_field(water_mass_max, "water_mass_max", 1, IntVect(0), false);

    read_field(water_sat_max, "water_sat_max", 1, IntVect(0), false);

    read_field(water_mass_inc, "water_mass_inc", 1, IntVect(0), false);

    read_field(evap_dry, "evap_dry", 1, IntVect(0), false);

    read_field(sensible_flux_canopy, "sensible_flux_canopy", 1, IntVect(0), false);

    read_field(sensible_flux_soil, "sensible_flux_soil", 1, IntVect(0), false);

    read_field(sensible_flux_air, "sensible_flux_air", 1, IntVect(0), false);

    read_field(latent_flux_canopy, "latent_flux_canopy", 1, IntVect(0), false);

    read_field(latent_flux_soil, "latent_flux_soil", 1, IntVect(0), false);

    read_field(latent_flux_air, "latent_flux_air", 1, IntVect(0), false);

    read_field(r_a, "r_a", 1, IntVect(0), false);

    read_field(r_b, "r_b", 1, IntVect(0), false);

    read_field(r_c, "r_c", 1, IntVect(0), false);

    read_field(r_d, "r_d", 1, IntVect(0), false);

    read_field(soil_evap_res, "soil_evap_res", 1, IntVect(0), false);

    read_field(canop_wet_frac, "canop_wet_frac", 1, IntVect(0), false);

    read_field(ref_height_field, "ref_height_field", 1, IntVect(0), false);

    read_field(prev_albedo_field, "prev_albedo_field", 1, IntVect(0), false);

    read_field(snow_age_tau_field, "snow_age_tau_field", 1, IntVect(0), false);

    for (int i = 0; i < static_cast<int>(unmapped_field_list.size()); i++) {
        read_field(*(lsm_var_fields[unmapped_field_list[i]]), "Data" + std::to_string(unmapped_field_list[i]),
                   1, IntVect(1,1,1), true);
    }

    is_first_step           = (saved_first_step != 0);
    mesoinput_initialized = (saved_mesoinput_initialized != 0);

    atmos_data_loaded         = true;
    atmos_init_pending = false;

    setup_layer_depths();
    setup_soil_vars();
    rebuild_restart_state();

    auto io_elapsed_time = amrex::second() - io_start_time;
    ParallelDescriptor::ReduceRealMax(io_elapsed_time,ParallelDescriptor::IOProcessorNumber());
    amrex::Print() << "    SLM Checkpoint load time = " << io_elapsed_time << " seconds." << '\n';
}
