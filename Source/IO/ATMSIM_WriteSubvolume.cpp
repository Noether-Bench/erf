#include <ATMSIM_STATE_LAW.H>
#include <ATMSIM.H>
#include <AtmSim_EpochTime.H>
#include <AtmSim_OutputSelect.H>
#include <AMReX_ParmParse.H>

using namespace amrex;

void
ATMSIM::setSubboxVariables (const std::string& subbox_var_str,
                         Vector<std::string>&  subbox_var_list)
{
    ParmParse pp(input_namespace);

    std::string nm;

    int subvolumeVarCount = pp.countval(subbox_var_str.c_str());

    if (subvolumeVarCount == 0)
    {
        subbox_var_list.push_back("x_velocity");
        subbox_var_list.push_back("y_velocity");
        subbox_var_list.push_back("z_velocity");

    } else {
        for (int i = 0; i < subvolumeVarCount; i++)
        {
            pp.get(subbox_var_str.c_str(), nm, i);

            if (!containerIncludes(subbox_var_list, nm)) {
                subbox_var_list.push_back(nm);
            }
        }
    }

    Vector<std::string> accepted_plot_names;

    const MoistureSlots& mi = solveConfig.humid_indices;

    atmsim_plotfile::Plot3DFieldAvailability capabilities;
    atmsim_plotfile::plot3d_fill_state_caps(capabilities,
                                                mi,
                                                micro->Get_Field_Moist_Size(),
                                                micro->Get_Total_Comp_Count());

    for (int i = 0; i < state_var_names.size(); ++i) {
        if ( containerIncludes(subbox_var_list, state_var_names[i]) ) {
            if ( atmsim_plotfile::plot3d_fixed_var_usable(state_var_names[i], capabilities) ) {
                accepted_plot_names.push_back(state_var_names[i]);
            }
        }
    }

    if (containerIncludes(subbox_var_list, "x_velocity")) {
        accepted_plot_names.push_back("x_velocity");
    }
    if (containerIncludes(subbox_var_list, "y_velocity")) {
        accepted_plot_names.push_back("y_velocity");
    }
    if (containerIncludes(subbox_var_list, "z_velocity")) {
        accepted_plot_names.push_back("z_velocity");
    }

    if (containerIncludes(subbox_var_list, "z_phys_mf") ||
        SolverSettings::grid_kind != MeshType::UniformSpacing) {
        accepted_plot_names.push_back("z_phys_mf");
    }

    for (int i = 0; i < computed_field_names.size(); ++i) {
        if ( containerIncludes(subbox_var_list,     computed_field_names[i]) &&
             containerIncludes(computed_subvol_field_names, computed_field_names[i]) ) {
            const bool keep_derived = ( mi.vapor_on() || (computed_field_names[i] != "unstable_cape") );
            if (keep_derived && mi.can_derive_var(computed_field_names[i]))
            {
                accepted_plot_names.push_back(computed_field_names[i]);
            }
        }
    }

    subbox_var_list = accepted_plot_names;
}

void
ATMSIM::SaveSubvolume (int isub,Vector<std::string> subbox_var_list)
{
    ParmParse pp("sim.subvol");

    Vector<Real> origin;
    Vector< int> ncell;
    Vector<Real> delta;


    int level_for_subvolume = 0;
    int offset = isub * AMREX_SPACEDIM;

    pp.getarr("origin",origin,offset,AMREX_SPACEDIM);
    pp.getarr("nxnynz", ncell,offset,AMREX_SPACEDIM);
    pp.getarr("dxdydz", delta,offset,AMREX_SPACEDIM);

    bool found = false;
    for (int i = 0; i <= finest_level; i++) {
        if (!found) {
            if (almostEqual(delta[offset+0],geom[i].CellSize(0)) &&
                almostEqual(delta[offset+1],geom[i].CellSize(1)) &&
                almostEqual(delta[offset+2],geom[i].CellSize(2)) ) {

                amrex::Print() << "SaveSubvolume:Resolution specified matches that of level " << i << std::endl;
                found = true;
                level_for_subvolume = i;
            }
        }
    }

    if (!found) {
        amrex::Abort("Resolution specified for subvol does not match the resolution of any of the levels.");
    }


    int i0 = static_cast<int>((origin[offset+0] - geom[level_for_subvolume].ProbLo(0)) * Real(1.0001) / delta[offset+0]);
    int j0 = static_cast<int>((origin[offset+1] - geom[level_for_subvolume].ProbLo(1)) * Real(1.0001) / delta[offset+1]);
    int k0 = static_cast<int>((origin[offset+2] - geom[level_for_subvolume].ProbLo(2)) * Real(1.0001) / delta[offset+2]);

    found = false;
    if (almostEqual(geom[level_for_subvolume].ProbLo(0)+i0*delta[offset+0],origin[offset+0]) &&
        almostEqual(geom[level_for_subvolume].ProbLo(1)+j0*delta[offset+1],origin[offset+1]) &&
        almostEqual(geom[level_for_subvolume].ProbLo(2)+k0*delta[offset+2],origin[offset+2]) )
    {
        amrex::Print() << "SaveSubvolume:Specified origin is the lower left corner of cell " << IntVect(i0,j0,k0) << std::endl;
        found = true;
    }

    if (!found) {
        amrex::Abort("Origin specified does not correspond to a node at this level.");
    }

    Box domain(geom[level_for_subvolume].Domain());

    Box bx(IntVect(i0,j0,k0),IntVect(i0+ncell[offset+0]-1,j0+ncell[offset+1]-1,k0+ncell[offset+2]-1));
    amrex::Print() << "SaveSubvolume:Box requested is " << bx << std::endl;

    if (!domain.contains(bx))
    {
        amrex::Abort("SaveSubvolume:Box requested is larger than the existing domain");
    }

    if (!grids[level_for_subvolume].contains(bx))
    {
        amrex::Abort("SaveSubvolume:Box requested is not covered by the grids of level " +
                     std::to_string(level_for_subvolume) + ", whose resolution it matches");
    }

    Vector<int> cs(AMREX_SPACEDIM);
    int count = pp.countval("chunk_size");
    if (count > 0) {
        pp.queryarr("chunk_size",cs,0,AMREX_SPACEDIM);
    } else {
        cs[0] = max_grid_size[0][0];
        cs[1] = max_grid_size[0][1];
        cs[2] = max_grid_size[0][2];
    }
    IntVect chunk_size(cs[0],cs[1],cs[2]);

    BoxArray ba(bx);
    ba.maxSize(chunk_size);

    amrex::Print() << "SaveSubvolume:BoxArray is " << ba << std::endl;

    Vector<std::string> varnames;
    varnames.insert(varnames.end(), subbox_var_list.begin(), subbox_var_list.end());

    int dst_comp_count = subbox_var_list.size();

    DistributionMapping dm(ba);

    MultiFab mf(ba, dm, dst_comp_count, 0);

    int plot_comp_cursor = 0;


    for (int i = 0; i < state_var_names.size(); ++i) {
        if (containerIncludes(subbox_var_list, state_var_names[i])) {
            const int conserved_comp = atmsim_plotfile::plot3d_cons_comp_of(state_var_names[i]);
            AMREX_ALWAYS_ASSERT(conserved_comp >= 0 && conserved_comp < vars_next[level_for_subvolume][Vars::cons].nComp());
            mf.ParallelCopy(vars_next[level_for_subvolume][Vars::cons],conserved_comp,plot_comp_cursor,1,0,0);
            plot_comp_cursor++;
        }
    }


    if (containerIncludes(subbox_var_list, "x_velocity") ||
        containerIncludes(subbox_var_list, "y_velocity") ||
        containerIncludes(subbox_var_list, "z_velocity"))
    {
        MultiFab mf_cc_velocity(grids[level_for_subvolume], dmap[level_for_subvolume], AMREX_SPACEDIM, 0);
        average_face_to_cellcenter(mf_cc_velocity,0,
                                   Array<const MultiFab*,3>{&vars_next[level_for_subvolume][Vars::xvel],
                                                            &vars_next[level_for_subvolume][Vars::yvel],
                                                            &vars_next[level_for_subvolume][Vars::zvel]});
        if (containerIncludes(subbox_var_list, "x_velocity")) {
            mf.ParallelCopy(mf_cc_velocity,0,plot_comp_cursor,1,0,0);
            plot_comp_cursor++;
        }
        if (containerIncludes(subbox_var_list, "y_velocity")) {
            mf.ParallelCopy(mf_cc_velocity,1,plot_comp_cursor,1,0,0);
            plot_comp_cursor++;
        }
        if (containerIncludes(subbox_var_list, "z_velocity")) {
            mf.ParallelCopy(mf_cc_velocity,2,plot_comp_cursor,1,0,0);
            plot_comp_cursor++;
        }
    }


    if (containerIncludes(subbox_var_list, "z_phys_mf")) {
        mf.ParallelCopy(*z_phys_center[level_for_subvolume],0,plot_comp_cursor,1,0,0);
        plot_comp_cursor++;
    }


    auto evaluate_derived = [&](const std::string& derived_label,
                                 MultiFab& input_mf,
                                 decltype(derived::derive_null)& derivation_callback)
    {
        if (containerIncludes(subbox_var_list, derived_label)) {
            MultiFab dmf(input_mf.boxArray(), input_mf.DistributionMap(), 1, 0);
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(dmf, TileXYOnly()); mfi.isValid(); ++mfi)
            {
                const Box& tbx = mfi.tilebox();
                auto& dfab = dmf[mfi];
                auto& sfab = input_mf[mfi];
                auto& zfab = (*z_phys_center[level_for_subvolume])[mfi];
                derivation_callback(tbx, dfab, 0, 1, sfab, zfab, Geom(level_for_subvolume),
                             static_cast<Real>(t_new[0]), nullptr, level_for_subvolume);
            }
            mf.ParallelCopy(dmf,0,plot_comp_cursor,1,0,0);
            plot_comp_cursor++;
        }
    };


    const MoistureSlots& mi = solveConfig.humid_indices;

    if (mi.vapor_on()) {
        evaluate_derived("temp",    vars_next[level_for_subvolume][Vars::cons], derived::derive_moist_temp);
    } else {
        evaluate_derived("temp",    vars_next[level_for_subvolume][Vars::cons], derived::derive_temp);
    }
    evaluate_derived("pottemp",       vars_next[level_for_subvolume][Vars::cons], derived::derive_pot_temp);
    evaluate_derived("KE",          vars_next[level_for_subvolume][Vars::cons], derived::derive_KE);
    evaluate_derived("scalar",      vars_next[level_for_subvolume][Vars::cons], derived::derive_scalar);
    evaluate_derived("soundspeed",  vars_next[level_for_subvolume][Vars::cons], derived::derive_sound_speed);
    if (mi.vapor_on()) {
        evaluate_derived("precipitable", vars_next[level_for_subvolume][Vars::cons], derived::derive_precipitable);
        evaluate_derived("unstable_cape",      vars_next[level_for_subvolume][Vars::cons], derived::derive_most_unstable_cape);
    }


    double time = t_new[level_for_subvolume];

    std::string sf = subbox_file_stem + "_" + std::to_string(isub);
    std::string subvolume_filename;

    if (real_time_in_pltname) {
        const std::string stamp_pattern = "%Y-%m-%d_%H:%M:%S";
        subvolume_filename = sf + formatStamp(start_time+time, stamp_pattern);
    } else {
       subvolume_filename = Concatenate(sf + "_", istep[0], file_name_digits);
    }

    amrex::Print() <<"Writing subvolume into " << subvolume_filename << std::endl;
    WriteSingleLevelPlotfile(subvolume_filename,mf,varnames,geom[level_for_subvolume],static_cast<amrex::Real>(time),istep[0]);

}
