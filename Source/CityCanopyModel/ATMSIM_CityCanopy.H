#ifndef ATMSIM_CITYCANOPY_H
#define ATMSIM_CITYCANOPY_H

#include <memory>
#include <string>

#include <AtmSim_NullUrban.H>

class CityCanopy {

public:

    CityCanopy () = default;

    ~CityCanopy () = default;

    void Set_Levels (const int& nlev, const amrex::Vector<int>& enabled_levels)
    {
        AMREX_ALWAYS_ASSERT(enabled_levels.size() == nlev);
        m_city_canopy_model.resize(nlev);
        m_active_levels = enabled_levels;
    }

    template<class NewCityCanopyModel>
    void installModel ()
    {
        m_first_active_level = -1;
        for (int lev = 0; lev < m_city_canopy_model.size(); ++lev) {
            if (m_active_levels[lev] == 1) {
                m_city_canopy_model[lev] = std::make_unique<NewCityCanopyModel>();
                if (m_first_active_level == -1) {
                    m_first_active_level = lev;
                }
            }
        }
    }

    void Define (const int& lev, SolverSettings& sc)
    {
        if (m_active_levels[lev] == 1) {
            m_city_canopy_model[lev]->Define(sc);
        }
    }

    void Init (const int& lev, const amrex::MultiFab& state_working,
               const amrex::MultiFab& u_wind_in, const amrex::MultiFab& v_wind_in,
               const amrex::Geometry& geom, const amrex::Real& advance_timestep,
               const amrex::MultiFab& z_phys_nd, const amrex::iMultiFab& land_use_category,
               const amrex::MultiFab& city_fraction)
    {
        if (m_active_levels[lev] == 1) {
            m_city_canopy_model[lev]->Init(state_working, u_wind_in, v_wind_in, geom, advance_timestep,
                                      z_phys_nd, land_use_category, city_fraction);
        }
    }

    void Advance (const int& lev, const amrex::Real& advance_timestep,
                  const amrex::Real& time, const amrex::Real& start_time,
                  const amrex::Geometry& geom, const amrex::MultiFab* z_phys_nd,
                  amrex::MultiFab& turbDiffusivity_lev, const amrex::Real& frac_day)
    {
        if (m_active_levels[lev] == 1) {
            m_city_canopy_model[lev]->Advance(advance_timestep, time, start_time, geom,
                                        z_phys_nd, turbDiffusivity_lev, frac_day);
        }
    }

    void Update_CityCanopy_Vars_Lev (const int& lev, amrex::MultiFab& state_working,
                                amrex::MultiFab& u_wind_in, amrex::MultiFab& v_wind_in)
    {
        if (m_active_levels[lev] == 1) {
            m_city_canopy_model[lev]->Update_CityCanopy_Vars(state_working, u_wind_in, v_wind_in);
        }
    }

    void Sync_Grid_State_Lev (const int& lev, amrex::MultiFab& state_working)
    {
        if (m_active_levels[lev] == 1) {
            m_city_canopy_model[lev]->Refresh_Cons_Fields(state_working);
        }
    }

    amrex::MultiFab* Get_Field_Ptr (const int& lev, const int& fieldIndex)
    {
        return m_active_levels[lev] ? m_city_canopy_model[lev]->CityCanopy_Field_Ptr(fieldIndex) : nullptr;
    }

    amrex::MultiFab* Get_Surface_Flux_Ptr (const int& lev, const int& fieldIndex)
    {
        return m_active_levels[lev] ? m_city_canopy_model[lev]->CityCanopy_Surface_Flux_Ptr(fieldIndex) : nullptr;
    }

    amrex::Geometry Get_CityCanopy_Geom (const int& lev)
    {
        return m_active_levels[lev] ? m_city_canopy_model[lev]->CityCanopy_Geom() : amrex::Geometry();
    }

    int Get_Field_Count ()
    {
        return (m_first_active_level != -1)
            ? m_city_canopy_model[m_first_active_level]->CityCanopy_Field_Count() : 0;
    }

    std::string Get_FieldName (const int& fieldIndex)
    {
        return (m_first_active_level != -1)
            ? m_city_canopy_model[m_first_active_level]->CityCanopy_FieldName(fieldIndex) : "";
    }

    int Get_FieldIndex (const int& lev, const std::string& varname)
    {
        return m_active_levels[lev] ? m_city_canopy_model[lev]->CityCanopy_FieldIndex(varname) : -1;
    }

    void set_city_canopy_flux_inputs (const int& lev, const amrex::Real& solar_declination_angle)
    {
        if (m_active_levels[lev] == 1) {
            m_city_canopy_model[lev]->set_surface_flux_inputs(solar_declination_angle);
        }
    }

    void set_city_canopy_terrain_inputs (
        const int& lev,
        const amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>& skin_temp_in,
        const amrex::Vector<amrex::Vector<std::unique_ptr<amrex::iMultiFab>>>& land_mask_in,
        const amrex::Vector<amrex::Vector<std::unique_ptr<amrex::iMultiFab>>>& land_use_category_in,
        const amrex::Vector<amrex::Vector<std::unique_ptr<amrex::MultiFab>>>& city_fraction_in,
        amrex::MultiFab* latitude_in, amrex::MultiFab* longitude_in)
    {
        if (m_active_levels[lev] == 1) {
            m_city_canopy_model[lev]->load_terrain_inputs(
                skin_temp_in[lev], land_mask_in[lev], land_use_category_in[lev], city_fraction_in[lev],
                latitude_in, longitude_in);
        }
    }

private:
    amrex::Vector<std::unique_ptr<NullCityCanopy>> m_city_canopy_model;
    amrex::Vector<int> m_active_levels;
    int m_first_active_level = -1;
};

#endif
