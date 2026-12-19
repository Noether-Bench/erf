#ifndef ATMSIM_RADIATION_SIMPLE_H
#define ATMSIM_RADIATION_SIMPLE_H

#include <memory>

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFabUtil.H>

#include <AtmSim_RadiationIface.H>
#include <AtmSim_StateData.H>
#include <ATMSIM_STATE_LAW.H>

class BulkFluxRadiation : public IRadModel
{
public:
    BulkFluxRadiation (const int&  ,
                     const SolverSettings& sc) {
        m_vapor_comp = sc.humid_indices.qv;
        m_cloud_water_comp = sc.humid_indices.qc;
        m_cloud_ice_comp = sc.humid_indices.qi;

        m_has_vapor = (m_vapor_comp >= 0);
        m_has_cloud_water = (m_cloud_water_comp >= 0);
        m_layer_ice     = (m_cloud_ice_comp >= 0);
    }

    ~BulkFluxRadiation () = default;

    virtual void Init (const amrex::Geometry& geom,
                       const amrex::BoxArray& ba,
                       amrex::MultiFab* state_working) override;

    virtual void Run (int& level,
                      int& step,
                      double& time,
                      const double& dt,
                      const amrex::BoxArray& ba,
                      amrex::Geometry& geom,
                      amrex::MultiFab* state_working,
                      amrex::iMultiFab* land_flag,
                      amrex::MultiFab* temp_surf,
                      const amrex::Vector<const amrex::MultiFab*>& land_input_ptrs,
                      const amrex::Vector<amrex::MultiFab*>& land_output_ptrs,
                      amrex::MultiFab* heat_rate_mf,
                      amrex::MultiFab* rad_flux_mf,
                      amrex::MultiFab* z_phys_mf,
                      amrex::MultiFab* z_sfc_val,
                      amrex::MultiFab* lat,
                      amrex::MultiFab* lon,
                      const bool refresh_forced,
                      amrex::Real& solar_declination_angle,
                      amrex::Real& frac_day) override;

    virtual void WriteHistory (const double &time) override;

private:
    bool m_has_vapor = false;
    bool m_has_cloud_water = false;
    bool m_layer_ice     = false;
    int  m_vapor_comp = -1;
    int  m_cloud_water_comp = -1;
    int  m_cloud_ice_comp = -1;

    amrex::Geometry m_geom;
    amrex::BoxArray m_ba;
    bool m_columns_split = false;

    amrex::MultiFab absorber_delta, flux;

    amrex::MultiFab history_mf;
    amrex::MultiFab edge_history_mf;

    static constexpr int history_z_comp       = 0;
    static constexpr int history_flux_comp    = 1;
    static constexpr int history_heating_comp = 2;
    static constexpr int n_history_comp  = 3;

    static constexpr int edge_ground_comp       = 0;
    static constexpr int edge_space_comp       = 1;
    static constexpr int edge_lid_comp      = 2;
    static constexpr int n_edge_history_comp = 3;
};

#endif
