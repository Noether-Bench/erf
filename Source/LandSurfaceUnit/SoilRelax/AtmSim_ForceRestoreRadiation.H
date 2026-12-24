#ifndef ATMSIM_RELAX_RAD_FORCING_H_
#define ATMSIM_RELAX_RAD_FORCING_H_

#include <memory>
#include <string>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <AtmSim_ForceRestoreLand.H>
#include <AtmSim_LandSurface.H>
#include <AtmSim_RadStruct.H>
#include <ATMSIM_EBALSurfaceMaps.H>

class RelaxRadForcing
{
public:
    static constexpr int SHORTWAVE_IN = 0;
    static constexpr int LONGWAVE_IN = 1;
    static constexpr int COMPONENT_COUNT = 2;

    RelaxRadForcing () = default;

    void resize (int nlevs_max, LandEbalModel& land, const RadiationChoice& radiation_options);

    [[nodiscard]] bool active () const {
        return m_radiation_options != nullptr && m_radiation_options->correlated_k_drives_ebal && m_restore_ground != nullptr && m_restore_ground->active();
    }

    [[nodiscard]] bool uses_radiation_input () const {
        return active() && m_radiation_options->ebal_use_radiation_fluxes;
    }

    void allocate_level_flags (int lev, const amrex::BoxArray& ba2d, const amrex::DistributionMapping& dm);

    [[nodiscard]] bool requires_radiation (int lev) const;

    [[nodiscard]] amrex::Vector<const amrex::MultiFab*> radiation_input_fields (int lev);

    void capture (int lev, const amrex::MultiFab& rad_flux_mf, int k_surface);

    void populate_surface_forcing (int lev, LandModelHost& lsm,
                       const amrex::MultiFab* surface_sensible_flux,
                       const amrex::MultiFab* surface_latent_flux,
                       int surface_level_index,
                       const EBALSurfaceMaps& surface_map_set,
                       const amrex::iMultiFab* land_flag_map);

    void compute_net_radiation (int lev);

    void post_dycore (int lev, int nstep, amrex::Real step_duration, LandModelHost& lsm,
                      const amrex::MultiFab* surface_sensible_flux,
                      const amrex::MultiFab* surface_latent_flux,
                      int surface_level_index,
                      const EBALSurfaceMaps& surface_map_set,
                      const amrex::iMultiFab* land_flag_map);

    [[nodiscard]] const amrex::MultiFab* down (int lev) const;

    void dump_checkpoint (int lev, const std::string& checkpointname) const;

    void restore_surface_fields (int lev, const std::string& restart_chkfile,
                          const amrex::Periodicity& period);

private:
    [[nodiscard]] bool held (int lev) const {
        return lev >= 0 && lev < static_cast<int>(m_incoming.size()) && m_incoming[lev] != nullptr;
    }

    LandEbalModel* m_restore_ground = nullptr;
    const RadiationChoice* m_radiation_options = nullptr;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_incoming;
    amrex::Vector<int> m_incoming_set;
    amrex::Vector<int> m_rrtmgp_ready;
};

#endif
