#ifndef ATMSIM_LAND_MODEL_HOST_H
#define ATMSIM_LAND_MODEL_HOST_H

#include <typeinfo>

#include <AMReX_PlotFileUtil.H>
#include <AMReX_MultiFabUtil.H>

#include <AtmSim_NullSurf.H>
#include <ATMSIM_SLAND.H>


class LandModelHost {

public:

    LandModelHost () { }

    ~LandModelHost () = default;

    void
    Set_Levels (const int& nlev) { m_landsurf_model.resize(nlev); }

    template<class NewLandModel>
    void
    installModel ()
    {
        for (int lev(0); lev<m_landsurf_model.size(); ++lev) {
            m_landsurf_model[lev] = std::make_unique<NewLandModel>();
        }
    }

    void
    Define (const int& lev,
            SolverSettings& sc)
    {
        m_landsurf_model[lev]->Define(sc);
    }

    void
    Init (const int& lev,
          const amrex::MultiFab& state_working,
          const amrex::MultiFab& u_wind_in,
          const amrex::MultiFab& v_wind_in,
          const amrex::Geometry& geom,
          const amrex::Geometry& geom0,
          amrex::Vector<amrex::BCRec>& domain_bc_records,
          amrex::IntVect& refRatio,
          const amrex::Real& advance_timestep,
          std::unique_ptr<amrex::MultiFab>& z_phys_nd,
          amrex::Vector<amrex::Vector<std::string>>& init_data_paths)
    {
        m_landsurf_model[lev]->Init(lev, state_working, u_wind_in, v_wind_in, geom, geom0,
                               domain_bc_records, refRatio, advance_timestep,
                               z_phys_nd, init_data_paths);
    }

    void
    Init (const int& lev,
          const amrex::MultiFab& state_working,
          const amrex::MultiFab& u_wind_in,
          const amrex::MultiFab& v_wind_in,
          const amrex::Geometry& geom,
          const amrex::Real& advance_timestep,
          std::unique_ptr<amrex::MultiFab>& z_phys_nd)
    {
        amrex::Vector<amrex::BCRec> domain_bc_records;
        amrex::IntVect refRatio(1);
        amrex::Vector<amrex::Vector<std::string>> init_data_paths;
        Init(lev, state_working, u_wind_in, v_wind_in, geom, geom,
             domain_bc_records, refRatio, advance_timestep,
             z_phys_nd, init_data_paths);
    }

    void
    Advance (const int& lev,
             amrex::MultiFab& state_working,
             amrex::MultiFab& u_lsm_in,
             amrex::MultiFab& yvel_lsm_in,
             amrex::MultiFab* heat_flux_out,
             amrex::MultiFab* moisture_flux_out,
             const SfcPrecipAccumFields& rainfall_sources,
             const double& t_fill_now,
             const double& dt_step_d,
             const int& nstep,
             const bool base_level_updated,
             amrex::MultiFab* z_node_heights)
    {
        amrex::Real time = static_cast<amrex::Real>(t_fill_now);
        amrex::Real advance_timestep = static_cast<amrex::Real>(dt_step_d);
        m_landsurf_model[lev]->Advance_Coupled(lev, state_working, u_lsm_in, yvel_lsm_in,
                                             heat_flux_out, moisture_flux_out,
                                             rainfall_sources,
                                             time, advance_timestep, nstep,
                                             base_level_updated, z_node_heights);
    }

    void
    Advance (const int& lev, const double& dt_step_d)
    {
        amrex::Real advance_timestep = static_cast<amrex::Real>(dt_step_d);
        m_landsurf_model[lev]->Advance(advance_timestep);
    }

    void Advance (const int& lev, const amrex::Real& dt,
                  const amrex::Real& time, const amrex::Real& start_time)
    {
        m_landsurf_model[lev]->Advance(dt, time, start_time);
    }

    void
    Plot (const int& lev, const int& nstep)
    {
        m_landsurf_model[lev]->Write_Land_Plotfile(nstep);
    }

    void
    Sync_Micro_Fields_Lev (const int& lev, amrex::MultiFab& state_working)
    {
        m_landsurf_model[lev]->Refresh_Micro_Vars(state_working);
    }

    void Update_Land_Vars_Lev (const int& lev, amrex::MultiFab& state_working,
                              amrex::MultiFab& u_wind_in, amrex::MultiFab& v_wind_in)
    {
        m_landsurf_model[lev]->Update_Land_Vars(state_working, u_wind_in, v_wind_in);
    }

    void
    Sync_Grid_State_Lev (const int& lev, amrex::MultiFab& state_working)
    {
        m_landsurf_model[lev]->Refresh_Cons_Fields(state_working);
    }

    amrex::MultiFab*
    Get_Field_Ptr (const int& lev, const int& fieldIndex) { return m_landsurf_model[lev]->Land_Data_Ptr(fieldIndex); }

    amrex::MultiFab*
    Get_Field_Ptr (const int& lev, const std::string& varname)
    {
        std::string name = varname;
        const int index = m_landsurf_model[lev]->Land_DataIndex(name);
        return (index >= 0) ? m_landsurf_model[lev]->Land_Data_Ptr(index) : nullptr;
    }

    bool
    Has_Land_Model () const { return !m_landsurf_model.empty() && m_landsurf_model[0] != nullptr; }

    amrex::MultiFab*
    Get_Surface_Flux_Ptr (const int& lev, const int& fieldIndex) { return m_landsurf_model[lev]->Land_Flux_Ptr(fieldIndex); }

    amrex::Geometry
    Get_Land_Geom (const int& lev ) { return m_landsurf_model[lev]->Land_Geom(); }

    int
    Get_Field_Count () { return m_landsurf_model[0]->Land_Data_Size(); }

    int
    flux_slot_count () { return m_landsurf_model[0]->Land_Flux_Size(); }

    std::string
    Get_FieldName (const int& fieldIndex) { return m_landsurf_model[0]->Land_DataName(fieldIndex); }

    amrex::Vector<std::string>
    List_FieldNames ()
    {
        amrex::Vector<std::string> names;
        if (m_landsurf_model.empty() || m_landsurf_model[0] == nullptr) {
            return names;
        }
        const int nvars = Get_Field_Count();
        names.reserve(nvars);
        for (int var = 0; var < nvars; ++var) {
            names.push_back(Get_FieldName(var));
        }
        return names;
    }

    int
    Get_FieldIndex (const int& lev, const std::string& varname) { return m_landsurf_model[lev]->Land_DataIndex(varname); }

    void
    bind_source_ptrs (const int& lev, const int& src_level_idx)
    {
        AMREX_ALWAYS_ASSERT(lev > 0);
        AMREX_ALWAYS_ASSERT(src_level_idx >= 0);
        AMREX_ALWAYS_ASSERT(m_landsurf_model[lev]->Lsm_ModelKind() == m_landsurf_model[src_level_idx]->Lsm_ModelKind());

        const int data_count = m_landsurf_model[lev]->Land_Data_Size();
        AMREX_ALWAYS_ASSERT(data_count == m_landsurf_model[src_level_idx]->Land_Data_Size());
        for (int fieldIndex(0); fieldIndex<data_count; ++fieldIndex) {
            m_landsurf_model[lev]->Land_Set_Donor_Data_Ptr(
                fieldIndex, m_landsurf_model[src_level_idx]->Land_Data_Ptr(fieldIndex));
        }

        const int flux_count = m_landsurf_model[lev]->Land_Flux_Size();
        AMREX_ALWAYS_ASSERT(flux_count == m_landsurf_model[src_level_idx]->Land_Flux_Size());
        for (int fieldIndex(0); fieldIndex<flux_count; ++fieldIndex) {
            m_landsurf_model[lev]->Land_Set_Donor_Flux_Ptr(
                fieldIndex, m_landsurf_model[src_level_idx]->Land_Flux_Ptr(fieldIndex));
        }

        const int num_unmapped = m_landsurf_model[lev]->Land_Unmapped_Size();
        AMREX_ALWAYS_ASSERT(num_unmapped == m_landsurf_model[src_level_idx]->Land_Unmapped_Size());
        for (int fieldIndex(0); fieldIndex<num_unmapped; ++fieldIndex) {
            m_landsurf_model[lev]->Land_Set_Donor_Unmapped_Ptr(
                fieldIndex, m_landsurf_model[src_level_idx]->Land_Unmapped_Ptr(fieldIndex));
        }

        const int num_surface_state = m_landsurf_model[lev]->Land_Surface_State_Size();
        AMREX_ALWAYS_ASSERT(num_surface_state == m_landsurf_model[src_level_idx]->Land_Surface_State_Size());
        for (int fieldIndex(0); fieldIndex<num_surface_state; ++fieldIndex) {
            m_landsurf_model[lev]->Land_Set_Donor_Surface_State_Ptr(
                fieldIndex, m_landsurf_model[src_level_idx]->Land_Surface_State_Ptr(fieldIndex));
        }

        m_landsurf_model[lev]->Land_Set_Donor_Has_Atmos_State(
            m_landsurf_model[src_level_idx]->Land_Has_Atmos_State());
    }

    void
    populate_from_source (const int& lev, const int& src_level_idx,
                            const amrex::IntVect& ref_ratio,
                            const LandTransferMode mode)
    {
        bind_source_ptrs(lev, src_level_idx);
        m_landsurf_model[lev]->Land_Interpolate_From_Donor(
            m_landsurf_model[src_level_idx]->Land_Atmos_Geom(),
            m_landsurf_model[src_level_idx]->Land_Geom(), ref_ratio, mode);
    }

    void
    rebuild_level_state (const int& lev,
                  const amrex::MultiFab& state_working,
                  const amrex::MultiFab& u_wind_in,
                  const amrex::MultiFab& v_wind_in,
                  const amrex::Geometry& geom,
                  const amrex::Geometry& geom0,
                  amrex::Vector<amrex::BCRec>& domain_bc_records,
                  amrex::IntVect& ref_ratio,
                  const amrex::Real& advance_timestep,
                  std::unique_ptr<amrex::MultiFab>& z_phys_nd,
                  amrex::Vector<amrex::Vector<std::string>>& init_data_paths,
                  const int src_level_idx = -1,
                  const amrex::IntVect& donor_ref_ratio = amrex::IntVect(1))
    {
        const bool has_donor_level = src_level_idx >= 0;
        if (has_donor_level) {
            bind_source_ptrs(lev, src_level_idx);
        }

        const amrex::Geometry& donor_geom = has_donor_level
            ? m_landsurf_model[src_level_idx]->Land_Atmos_Geom() : geom;
        const amrex::Geometry& donor_land_geom = has_donor_level
            ? m_landsurf_model[src_level_idx]->Land_Geom() : geom;
        m_landsurf_model[lev]->Land_Regrid_Level(
            lev, state_working, u_wind_in, v_wind_in, geom, geom0, domain_bc_records,
            ref_ratio, advance_timestep, z_phys_nd, init_data_paths,
            donor_geom, donor_land_geom, donor_ref_ratio, has_donor_level);
    }

    void
    bind_base_data_ptr (const int& lev) {
        if ( (lev > 0) && typeid(m_landsurf_model[lev]) == typeid(m_landsurf_model[0]) ) {
            int data_count = this->Get_Field_Count();
            for (int fieldIndex(0); fieldIndex<data_count; ++fieldIndex) {
                amrex::MultiFab* Base_Data_Ptr = this->Get_Field_Ptr(0, fieldIndex);
                m_landsurf_model[lev]->Land_Set_Base_Data_Ptr(fieldIndex, Base_Data_Ptr);
            }
        } else {
            amrex::Abort("Differing types of land surface models across levels is not supported!");
        }
    }

    std::string
    fetch_flux_label (const int& fieldIndex) { return m_landsurf_model[0]->Land_FluxName(fieldIndex); }

    int
    Get_FluxSlot (const int& lev, const std::string& varname) { return m_landsurf_model[lev]->Land_FluxIndex(varname); }

    void
    bind_base_flux_ptr (const int& lev) {
        if ( (lev > 0) && typeid(m_landsurf_model[lev]) == typeid(m_landsurf_model[0]) ) {
            int flux_count = this->flux_slot_count();
            for (int fieldIndex(0); fieldIndex<flux_count; ++fieldIndex) {
                amrex::MultiFab* Base_Flux_Ptr = this->Get_Surface_Flux_Ptr(0, fieldIndex);
                m_landsurf_model[lev]->Land_Set_Base_Flux_Ptr(fieldIndex, Base_Flux_Ptr);
            }
        } else {
            amrex::Abort("Differing types of land surface models across levels is not supported!");
        }
    }

    bool
    Get_LAND_Update_Status (const int& lev) { return m_landsurf_model[lev]->Get_State_Updated(); }

    [[nodiscard]] bool
    uses_private_ground_driver (const int& lev) const
    {
        return lev >= 0 && lev < static_cast<int>(m_landsurf_model.size()) && m_landsurf_model[lev] &&
               m_landsurf_model[lev]->uses_private_ground_driver();
    }

    std::unordered_map<std::string,std::string>&
    Get_MESOInputNames () { return m_landsurf_model[0]->Land_MESOInputNames(); }

    int
    Get_Land_Step (const int& lev) const { return m_landsurf_model[lev]->Get_Land_Step(); }

    void
    Set_Land_Step (const int& lev, int step) { m_landsurf_model[lev]->Set_Land_Step(step); }

    void
    Write_Land_Restart (const int& lev, const std::string& dir) const { m_landsurf_model[lev]->Write_Land_Restart(dir); }

    void
    Read_Land_Restart (const int& lev, const std::string& dir) { m_landsurf_model[lev]->Read_Land_Restart(dir); }

    void
    Read_Land_Restart (const int& lev, const std::string& dir, const amrex::Vector<int>& nest_slot_ids)
    {
        m_landsurf_model[lev]->Read_Land_Restart(dir, nest_slot_ids);
    }

    std::vector<atmsim_meso_nest::LandRestartEntry>
    Get_Land_Restart_Records (const int& lev) const
    {
        if (lev < 0 || lev >= static_cast<int>(m_landsurf_model.size()) || !m_landsurf_model[lev]) {
            return {};
        }
        return m_landsurf_model[lev]->Get_Land_Restart_Records();
    }

    void
    Set_MESO_Nest_Hierarchy (const atmsim_meso_nest::MesoNestHierarchy* hierarchy)
    {
        for (auto& model : m_landsurf_model) {
            if (model) { model->Set_MESO_Nest_Hierarchy(hierarchy); }
        }
    }

    void
    Plot_Land_Data (const OutputFormat plotfile_type,
                   double time,
                   const amrex::Vector<int> &level_steps,
                   const amrex::Vector<amrex::IntVect> &ref_ratio, const int finest_level)
    {
        int nlev = finest_level + 1;
        int num_nonempty_levels = finest_level + 1;
        int nvar = this->Get_Field_Count();
        amrex::Vector<std::string> varnames;

        if (this->Get_Field_Ptr(0,0)) {
            varnames.resize(nvar);
            m_land_geom_lev.resize(nlev);
            m_land_data_lev.resize(nlev);
            std::string plotfilename = amrex::Concatenate(plot_file_land, level_steps[0], 5);
            for (int lev = 0; lev <= finest_level; ++lev) {
                m_land_geom_lev[lev] = this->Get_Land_Geom(lev);

                if (m_land_geom_lev[lev].Domain().isEmpty()) {
                    num_nonempty_levels--;
                    continue;
                }

                amrex::MultiFab* mf_land = this->Get_Field_Ptr(lev,0);
                amrex::IntVect ng(0,0,0);
                amrex::BoxArray ba = mf_land->boxArray();
                amrex::DistributionMapping dm = mf_land->DistributionMap();
                m_land_data_lev[lev].define(ba, dm, nvar, ng);
                for (int n(0); n<nvar; ++n) {
                    mf_land = this->Get_Field_Ptr(lev,n);
                    amrex::MultiFab::Copy(m_land_data_lev[lev],*(mf_land),0,n,1,0);
                    if (lev==0) varnames[n] = this->Get_FieldName(n);
                }
            }
            if (plotfile_type == OutputFormat::Amrex
                ) {
                WriteMultiLevelPlotfile (plotfilename, num_nonempty_levels, GetVecOfConstPtrs(m_land_data_lev),
                                            varnames, m_land_geom_lev, static_cast<amrex::Real>(time),
                                            level_steps, ref_ratio);
            } else {
                amrex::Abort("Dont know this plotfile_type");
            }

            m_land_geom_lev.clear();
            m_land_data_lev.clear();
        }

        if (num_nonempty_levels > 0 && m_landsurf_model[0]->Lsm_ModelKind() == LSM_Kind::SLM)
        {
            amrex::Vector<amrex::MultiFab> plot_fab_2d(finest_level+1);
            amrex::Vector<amrex::Geometry> plot_geometry_2d(finest_level+1);
            amrex::Vector<std::string> plot_field_names_2d;
            std::string plot_path_2d = amrex::Concatenate(plot_file_land + "2D_", level_steps[0], 5);
            for (int lev = 0; lev <= finest_level; ++lev) {
                static_cast<SLM*>(m_landsurf_model[lev].get())->writeSLand_Data(plotfile_type, static_cast<amrex::Real>(time), plot_file_land, level_steps[0], lev, finest_level, plot_fab_2d[lev], plot_geometry_2d[lev], plot_field_names_2d);
            }
            if (plotfile_type == OutputFormat::Amrex) {
                amrex::WriteMultiLevelPlotfile(plot_path_2d, finest_level+1, GetVecOfConstPtrs(plot_fab_2d), plot_field_names_2d, plot_geometry_2d, static_cast<amrex::Real>(time), level_steps, ref_ratio);
            }
        }
    }

    void set_LAND_precip_input (const int& lev,
                               const amrex::MultiFab* precip_rate_in)
    {
        m_landsurf_model[lev]->load_precip_input(precip_rate_in);
    }

    void set_LAND_terrain_inputs (const int& lev,
                                 const amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>& surface_temp_in,
                                 const amrex::Vector<amrex::Vector<std::unique_ptr<amrex::iMultiFab>>>& land_mask_in)
    {
        m_landsurf_model[lev]->load_terrain_inputs(surface_temp_in[lev], land_mask_in[lev]);
    }

    template<class ModelBackend>
    ModelBackend* get_model_at_level (const int &lev) {
        return static_cast<ModelBackend*>(m_landsurf_model[lev].get());
    }

    void SaveSnapshot (const int &lev, const std::string &checkpointname) const
    {
        m_landsurf_model[lev]->SaveSnapshot(lev, checkpointname);
    }

    void RestoreSnapshot (const int &lev, const std::string &checkpointname)
    {
        m_landsurf_model[lev]->RestoreSnapshot(lev, checkpointname);
    }

private:

    amrex::Vector<std::unique_ptr<NoLandSurf>> m_landsurf_model;

    std::string plot_file_land {"plt_lsm_"};

    amrex::Vector<amrex::Geometry> m_land_geom_lev;

    amrex::Vector<amrex::MultiFab> m_land_data_lev;

};
#endif
